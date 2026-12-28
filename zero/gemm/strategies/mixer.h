// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the hyper-connection
// mixers' up projection and gated mean of a prompt chunk in one launch (kernels/hc_x.cl hc_upmix), in place of the int8
// up GEMM's two passes and hc_gate_mean_quant (engine_flashnext.h hc_mix, ARC_HC_W8). Qwen4 only: Flash Next's low rank
// pads to 512, the kernel takes 256. The gates, HC x E floats a token, stay in registers: before, the first pass wrote
// them, the second read and wrote them and the mean read them. Bit for bit the separate launches', checked at each
// form's first use.
// ARC_HC_UPMIX=1 / 0, else the kind's default (gemm::GpuDefaults::hc_upmix); =8 / 16 / 32: on, with so many tokens a
// sub-group.
static int hc_upmix_env() {
  static const int e = [] {
    const char* s = getenv("ARC_HC_UPMIX");
    if (!s) return -1;
    const int v = atoi(s);
    if (v == 0 || v == 1 || v == 8 || v == 16 || v == 32) return v;
    zlog::eprintf("inferzero: ARC_HC_UPMIX=%s not supported (0, 1, 8, 16 or 32): the default\n", s);
    return -1;
  }();
  return e;
}

// The plan: tokens a sub-group (0: the separate launches), the DPAS or DP4a form and the register file. Tokens: ocloc
// 26.40, every row type, scratch messages: DPAS 32 at 256 registers 0 (bmg-g21), DP4a 16 at 256 registers 0 (mtl-h,
// dg2-g10; 32 spills 103-217), 8 at 128 registers 0: Xe-LP's, which has no 256-register mode
struct HcUpmixPlan {
  int tm = 0;
  bool xmx = false, g256 = true, res = false;  // (res: xn from the streams, -DHX_RES, ARC_HC_CNORM)
};
HcUpmixPlan plan_hc_upmix(const GpuWeight& up, int KP, int Mp) const {
  HcUpmixPlan p;
  const int env = hc_upmix_env();
  if (env == 0 || (env < 0 && !gemm_defaults().hc_upmix)) return p;
  // (the kernel takes one superblock a row and whole sub-groups of columns)
  if (KP != 256 || up.K != 256 || hp.n_embd % 256 || up.N != hp.hce() || Mp % 8) return p;
  // (the streams a power of two: the mean's int8 rows are made from mean * HC, which must be exact)
  if (hp.hc_n & (hp.hc_n - 1)) return p;
  // (Q8_0 rows in gemm.cl's layout, so only where the planner sends the product to that tile)
  if (up.type == GGML_Q8_0) {
    if (x16_ || up.gemm_qtype != GGML_Q8_0 || plan_dense(up, Mp, 0, false).route != gemm::Route::Tile) return p;
  } else if (up.type != kHcQ8S || !up.raw)
    return p;
  p.xmx = gemm_on_xmx(GGML_Q8_0);
  const bool xelp = zrt::grf_xe_lp();
  int tm = env > 1 ? env : p.xmx ? 32 : xelp ? 8 : 16;
  while (tm > 8 && Mp % tm) tm /= 2;
  p.tm = tm;
  p.g256 = !xelp && tm > 8;
  return p;
}

// each form's first-use check: 1 the same bits, -1 it differed or did not build (the separate launches kept)
std::unordered_map<int, int> hc_upmix_state_;
int hc_upmix_key(const GpuWeight& up, const HcUpmixPlan& p, bool res) const {
  return (res ? 256 : 0) + p.tm * 4 + (up.type == kHcQ8S ? 2 : 0) + (p.xmx ? 1 : 0);
}

cl_kernel hc_upmix_kernel(const GpuWeight& up, const HcUpmixPlan& p) {
  const bool q8s = up.type == kHcQ8S;
  const std::string grf = p.g256 ? "-cl-intel-256-GRF-per-thread " : "";
  const std::string defs = grf + "-DHX_TM=" + std::to_string(p.tm) +
                           (p.xmx ? " -DHX_XMX" : "") + (q8s ? " -DHX_Q8S" : "") + (q8s && q2mm_ ? " -DHX_CHAIN" : "") +
                           (p.res ? " -DHX_RES" : "");
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  try {
    return kernel("hcx", defs, "hc_upmix");
  } catch (const std::exception& e) {
    zlog::eprintf("inferzero: hc_upmix does not build (%s): the mixers' separate launches kept (please report)\n",
                  e.what());
    return nullptr;
  }
}

// hco_ [Mp][E] = the gated mean of hc_xn_ under the up projection of the two int8 passes a0 / s0 (the values) and a1 /
// s1 (their residual's); p.res: of the streams x_ times rinv [HC][Mp] and the norm's weights nw, hc_xn_ not read
void hc_upmix(cl_kernel k, const GpuWeight& up, const HcUpmixPlan& p, int Mp, cl_mem a0, cl_mem s0, cl_mem a1,
              cl_mem s1, cl_mem nw, cl_mem rinv) {
  const GemmRouteScope rs(*this, gemm::Route::Tile);
  const int E = hp.n_embd, HC = hp.hc_n, W = up.N;
  cl_mem wq = up.raw, wh = up.raw;
  if (up.type == GGML_Q8_0) w8_form("hc_up", up, wq, wh);
  int e = E, hc = HC;
  set_args(k, 0, wq, wh, a0, s0, a1, s1, p.res ? x_ : hc_xn_, e, hc, hco_);
  if (p.res) set_args(k, 10, nw, rinv);
  const int rows = Mp / p.tm;
  int wgy = 1;
  while (wgy < 4 && rows % (wgy * 2) == 0) wgy *= 2;
  size_t gws[2] = {(size_t)E, (size_t)rows}, lws[2] = {16, (size_t)wgy};
  const uint64_t act = 2ull * Mp * (256 + 4) + 4ull * Mp * W + 4ull * Mp * E;
  // (the activation-bytes budget counts the planned products: Q8_0 rows' up was one, hc_gemm_q8s never was)
  if (zrt::launch_stats && up.type == GGML_Q8_0) gemm::act_bytes_n.fetch_add(act, std::memory_order_relaxed);
  launch_bytes((uint64_t)W * (up.type == kHcQ8S ? 320 : 288) + act, 4ull * Mp * W * 256, p.xmx);
  run("hc_upmix", k, 2, gws, lws);
}

// A form's first use: after the fused launch and its int8 rows, the separate ones (run_old: the chunk goes on with
// their results), compared whole: the mean, and the int8 rows and scales of each pass (a residual a last bit apart
// showed in the logits and not in the mean, 2026-12-15).
template <class Old>
void hc_upmix_first_use(int key, int Mp, int act32, const Old& run_old) {
  const size_t E = (size_t)hp.n_embd, M = (size_t)Mp;
  auto results = [&] {
    std::vector<std::vector<uint8_t>> r;
    auto rd = [&](cl_mem b, size_t n) {
      r.emplace_back(n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, 0, n, r.back().data(), 0, nullptr, nullptr));
    };
    rd(hco_, M * E * 4);
    for (int ps = 0; ps < (q2mm_ ? 2 : 1); ++ps) {
      rd(ps ? from(aq_, q2_aq_) : aq_, M * E);
      rd(ps ? from(asc_, q2_sc_) : asc_, M * (E / (act32 ? 32 : 256)) * 4);
      rd(ps ? from(absum_, q2_ab_) : absum_, M * (E / 16) * 2);
    }
    return r;
  };
  const auto a = results();
  run_old();
  const auto b = results();
  const bool same = a == b;
  hc_upmix_state_[key] = same ? 1 : -1;
  zlog::eprintf("inferzero: HC mixers' up projection and mean in one launch (ARC_HC_UPMIX, %d tokens, %s, %s rows%s): "
                "%s\n",
                key % 256 / 4, key & 1 ? "XMX" : "DP4a", key & 2 ? "Q8S" : "Q8_0",
                key >= 256 ? ", from the streams" : "",
                same ? "the separate launches' results bit for bit"
                     : "DIFFERS: the separate launches kept (please report)");
}
