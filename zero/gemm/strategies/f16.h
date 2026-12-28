// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the f16 strategy of the
// shared GEMM layer (docs/design-shared-gemm.md 3.3 `f16_encoder`). The vision and audio encoders' products: the
// file's f16 weights, f32 input rows, f32 sums. The caller describes the product (gemm::F16In); plan_f16 picks the form
// and its values (gemm::F16Params); mm_f16 runs it. Before, each of the four encoders launched vit_gemm_f16 itself. Its
// forms:
//   vit_gemm_f16 (ops_vit.cl): 16 fma a step on the vector units, every GPU; bit for bit as before
//   vit_gemm_x (vit_x.cl): f16 DPAS with f32 sums on GPUs with XMX, at their 16 or 8 lanes. Not bit-identical

void linear_f16(const char* name, const gemm::F16In& a,
                const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) return run_f16(name, a);
  gemm::GemmOp op;
  op.op = gemm::OpKind::F16, op.name = name, op.route = gemm::Route::VitF16, op.f16 = &a, op.from = &from;
  gemm_run(op);
}
void run_f16(const char* name, const gemm::F16In& a) {
  const gemm::Plan p = plan_f16(a);
  gemm_check_plan(gemm::OpKind::F16, p, name, nullptr);  // (the layer on: its catalog entry, ARC_GEMM_PLAN's line)
  const GemmRouteScope rs(*this, gemm::Route::VitF16);
  mm_f16(name, a, p.f16);
}
// ARC_VIT_XMX: the encoders' f16 products on XMX. 1 on, 0 off, unset the GPU kind's default (GpuDefaults::vit_xmx);
// 2 the same kernel with its DPAS emulated, on any GPU (tests; ARC_VIT_XMX_LANES=8 its 8-lane form)
int vit_xmx_mode() const {
  static const int env = getenv("ARC_VIT_XMX") ? atoi(getenv("ARC_VIT_XMX")) : -1;
  if (env == 2) return 2;
  return (env < 0 ? gemm_defaults().vit_xmx : env != 0) && cl_.xmx ? 1 : 0;
}
// the form for this encoder's line in the log (E0)
std::string f16_path_name() {
  return f16x_ok() ? "f16 GEMMs on XMX" + std::string(vit_xmx_mode() == 2 ? " (DPAS emulated: tests)" : "")
                   : "f16 GEMMs (vit_gemm_f16, no XMX)";
}
gemm::Plan plan_f16(const gemm::F16In& a) {
  gemm::Plan p;
  p.route = gemm::Route::VitF16;
  p.shape = gemm::shape_of(a.n);
  gemm::F16Params& f = p.f16;
  // (more than 8 rows: one to eight of them leave the DPAS's other rows idle and gain nothing from a pass of their own)
  if (a.n > 8 && a.K % 16 == 0 && a.N % 16 == 0 && f16x_ok()) {
    f.lanes = f16x_lanes();
    f.rows = 64;
    p.why = "vit_gemm_x";
  } else {
    p.why = "vit_gemm_f16";
    f.rows = 16;
  }
  return p;
}
void mm_f16(const char* name, const gemm::F16In& a, const gemm::F16Params& f) {
  int ld = a.lda, K = a.K, lc = a.ldc, co = a.c_off, ac = a.acc ? 1 : 0;
  const auto flops = [&](int rows, bool x) {  // (--prof: the rows and weights read once, the f32 outputs)
    launch_flops((uint64_t)a.N * K * 2 + (uint64_t)rows * (K * (x ? 2 : 4) + a.N * 4 * (1 + ac)),
                 2ull * rows * a.N * K, x);
  };
  if (!f.lanes) {
    // (the sub-groups of a work-group, f.wgy row tiles, share the weight columns through L1)
    // (256 registers: at 128 it spills, 2.2x slower. 16 rows a sub-group: 8 was 36 % slower on the Qwen3 audio encoder)
    cl_kernel k = kernel("ops", "-DVIT -cl-intel-256-GRF-per-thread", "vit_gemm_f16");
    int mv = a.n;
    set_args(k, 0, a.A, ld, a.w, K, a.C, lc, co, ac, mv);
    const int tiles = a.M / f.rows;
    int wgy = f.wgy;
    while (tiles % wgy) wgy /= 2;
    size_t g[2] = {(size_t)a.N, (size_t)tiles}, lw[2] = {16, (size_t)wgy};
    flops(a.n, false);
    run(name, k, 2, g, lw);
    return;
  }
  // (1,024 rows at a time, so the f16 copy of the rows stays at a few MB whatever the picture)
  constexpr int kRows = 1024;
  const size_t need = (size_t)std::min(kRows, (a.n + f.rows - 1) / f.rows * f.rows) * K * 2;
  if (!f16x_rs_) f16x_rs_ = buf((size_t)kRows * 4);
  if (need > f16x_cap_) {
    if (f16x_p_) {
      clFinish(cl_.queue);  // (its last launch may still read it)
      free_buf(f16x_p_);
    }
    f16x_p_ = buf(need);
    f16x_cap_ = need;
  }
  cl_kernel kp = f16x_kernel("vit_pack_x", f), kx = f16x_kernel("vit_gemm_x", f);
  for (int r0 = 0; r0 < a.n; r0 += kRows) {
    int mv = std::min(kRows, a.n - r0);
    const int tiles = (mv + f.rows - 1) / f.rows;
    set_args(kp, 0, from(a.A, (size_t)r0 * ld * 4), ld, K, mv, f16x_p_, f16x_rs_);
    size_t gp[2] = {128, (size_t)tiles * f.rows / 8}, lp[2] = {128, 1};
    run(name, kp, 2, gp, lp);
    set_args(kx, 0, f16x_p_, f16x_rs_, a.w, K, from(a.C, (size_t)r0 * lc * 4), lc, co, ac, mv);
    int wgy = f.wgy;
    while (tiles % wgy) wgy /= 2;
    size_t g[2] = {(size_t)a.N, (size_t)tiles}, lw[2] = {16, (size_t)wgy};
    flops(mv, true);
    run(name, kx, 2, g, lw);
  }
}
cl_mem f16x_p_ = nullptr, f16x_rs_ = nullptr;  // (vit_pack_x's rows in f16 and their scales)
size_t f16x_cap_ = 0;
int f16x_lanes() const {
  static const int env = getenv("ARC_VIT_XMX_LANES") ? atoi(getenv("ARC_VIT_XMX_LANES")) : 0;
  return vit_xmx_mode() == 2 && (env == 8 || env == 16) ? env : cl_.xmx && cl_.sg8 ? 8 : 16;
}
cl_kernel f16x_kernel(const char* name, const gemm::F16Params& f) {
  // (64 rows fit 128 registers on every XMX kind without a spill: ocloc 26.40; the emulation takes 256)
  const bool emu = vit_xmx_mode() == 2;
  return kernel("vitx", std::string(emu ? "-cl-intel-256-GRF-per-thread -DTILE_EMU " : "") + "-DVX_LANES=" +
                            std::to_string(f.lanes) + " -DVX_TM=" + std::to_string(f.rows), name);
}
// vit_gemm_x may run here: wanted, and its first-use check passed. The check, once a device: a product of random rows
// and weights against vit_gemm_f16, stored and added, with rows of very different sizes, one of zeros and some past the
// valid ones
bool f16x_ok() {
  if (!vit_xmx_mode()) return false;
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + std::to_string(f16x_lanes());
  auto it = known.find(key);
  if (it == known.end()) it = known.emplace(key, f16x_check()).first;
  return it->second;
}
bool f16x_check() {
  zrt::LaunchReal real_;  // (run for real under runz --spill-dry: the check comes at the kernel's first use)
  const int K = 1152, N = 48, n = 75, M = 80, ldc = 64, off = 16;
  uint32_t seed = 90121;
  const auto rnd = [&] { return (float)((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f; };
  std::vector<float> A((size_t)M * K), C((size_t)M * ldc), out[2];
  std::vector<uint16_t> W((size_t)N * K);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) A[(size_t)m * K + k] = m == 7 ? 0.0f : rnd() * std::ldexp(1.0f, m % 40 - 20);
  for (auto& v : W) {  // (f16 values of both signs from 2^-6 to 2^-3)
    rnd();
    v = (uint16_t)((seed >> 8 & 0x83FF) | (9 + (seed >> 24) % 3) << 10);
  }
  for (int m = 0; m < M; ++m)
    for (int c = 0; c < ldc; ++c) C[(size_t)m * ldc + c] = m == 7 ? 1.0f : std::ldexp(rnd(), m % 40 - 20);
  std::vector<cl_mem> bufs;
  const auto mk = [&](const void* p, size_t bytes) { bufs.push_back(buf(bytes, p)); return bufs.back(); };
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  double worst = 0;
  std::string err;
  try {
    const cl_mem bA = mk(A.data(), A.size() * 4), bW = mk(W.data(), W.size() * 2);
    for (const bool acc : {false, true}) {
      for (int x = 0; x < 2; ++x) {
        gemm::F16In a;
        a.A = bA, a.lda = K, a.w = bW, a.K = K, a.N = N, a.C = mk(C.data(), C.size() * 4), a.ldc = ldc, a.c_off = off;
        a.acc = acc, a.M = M, a.n = n;
        gemm::F16Params f;
        if (x) f.lanes = f16x_lanes(), f.rows = 64;
        mm_f16("vit_gemm_check", a, f);
        out[x].resize(C.size());
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, a.C, CL_TRUE, 0, C.size() * 4, out[x].data(), 0, nullptr, nullptr));
      }
      for (int m = 0; m < M; ++m) {  // (each row against its own size; what neither may write: the same bits)
        double ss = 0, d = 0;
        for (int c = 0; c < ldc; ++c) {
          const float a = out[0][(size_t)m * ldc + c], b = out[1][(size_t)m * ldc + c];
          if (m >= n || c < off) {
            if (a != b) d = INFINITY;
            continue;
          }
          ss += (double)a * a;
          d = std::isfinite(b) ? std::max(d, std::fabs((double)a - b)) : INFINITY;
        }
        if (d > 0) worst = std::max(worst, ss > 0 ? d / std::sqrt(ss / N) : INFINITY);
      }
    }
  } catch (const zrt::GpuWaitError&) {
    for (cl_mem& m : bufs) free_buf(m);
    throw;
  } catch (const std::exception& e) {
    err = e.what();
  }
  for (cl_mem& m : bufs) free_buf(m);
  const bool ok = err.empty() && worst < 5e-3;
  if (ok)
    LOG_INF("inferzero: the encoders' f16 products on XMX (vit_gemm_x, %d lanes): %.1e of a row's size from "
            "vit_gemm_f16\n", f16x_lanes(), worst);
  else
    zlog::eprintf("inferzero: the encoders' f16 products on XMX (vit_gemm_x) %s: vit_gemm_f16 kept (please report)\n",
                  err.empty() ? ("differ by " + std::to_string(worst) + " of a row's size").c_str()
                              : ("do not run (" + err + ")").c_str());
  return ok;
}
