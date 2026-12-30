// DeepSeek-V4.1-Flash DSpark drafter (dspark-DeepSeek-V4.1-Flash-*.gguf): a part of class Engine (zero/engine.h),
// included inside the class body after engine_moe.h and before engine_drafters.h. Not a header of its own.
//
// The drafter is a 3-layer dflash block (4 residual streams like the target, its MoE 128 experts from the target's
// shapes). Its context is the mean of the target's 4 HC streams at the 3 harvested layers (dflash.target_layers),
// after Engram and before the layer's HC mix (dsd_tap_hook -> dsd_tap_mean), concatenated in order, projected by fc
// [nt * E -> E] and normalized (enc.output_norm). Each committed position's keys are linear attn_kv over that main_x,
// RMS-normed (attn_kv_a_norm) and plain-RoPE'd, kept f32 in a ring of sliding_window (dsd_ring_, W positions).
// A draft is one non-causal block of B rows (anchor token, then B - 1 mask tokens) at positions pos .. pos + B - 1:
// each layer HC mix / collapse, q_a -> q_a_norm -> q_b, kv norm + RoPE, dsd_attn over the ring's last W positions,
// the block's own rows and the sink, grouped output LoRA, expand, FFN mix / collapse, layer_moe, expand. The final
// collapse (last FFN mix pre, unnormed) gives the hidden rows; output_norm + the target's lm_head give base logits;
// the Markov chain (markov_w1 [R][vocab] host, markov_w2 [R][vocab] BF16, the output head's vocabulary slice on a
// split) biases each slot's logits, the confidence head (conf_proj: hidden | markov) truncates the block from the
// front when below opt.mtp_min_p, and the argmax drafts are returned (mtp_global_argmax on a tensor split).
// Verified drafts are the target's ordinary verify(): the taps of rows pos .. pos + accepted are committed to the
// ring. All drafter weights are replicated whole on every GPU of a tensor split (the experts are not routed by the
// split: tp_moe_off_ while the drafter runs); the base logits and markov_w2 are this shard's vocabulary slice.

 public:
  bool dsd_on() const { return hp.ds41 && dsd_; }
  uint64_t dsd_drafted_ = 0, dsd_accepted_ = 0, dsd_steps_ = 0;
  void dsd_stats_reset() { dsd_drafted_ = dsd_accepted_ = dsd_steps_ = 0; }

 private:
  struct DsdLayer {
    Layer moe;  // (the layer's MoE block: layer_moe with hp.n_expert 128, n_expert_used 3, n_ff_exp 2304)
    GpuWeight q_a, q_b, kv, out_b;
    std::vector<GpuWeight> out_a;  // (one per output group: rows g * OL .. of attn_output_a)
    cl_mem q_a_norm = nullptr, kv_norm = nullptr, sinks = nullptr;
    cl_mem attn_norm = nullptr, ffn_norm = nullptr, ebias = nullptr;
    cl_mem hc_fn[2] = {}, hc_base[2] = {}, hc_scale[2] = {};
    cl_mem ring = nullptr;  // (this layer's context keys [W][D] f32, a view of dsd_ring_)
  };
  std::unique_ptr<GgufFile> dsd_f_;
  bool dsd_ = false;
  std::vector<DsdLayer> dsd_l_;
  std::vector<int> dsd_tl_;      // (the target layers whose residual means feed fc, in order)
  std::vector<int> dsd_tapidx_;  // (target layer -> tap index, -1 elsewhere)
  int dsd_B_ = 5, dsd_W_ = 128, dsd_R_ = 256, dsd_mask_ = 128799;
  int dsd_QL_ = 1280, dsd_G_ = 8, dsd_OL_ = 1024;
  double dsd_base0_ = 10000.0;
  int dsd_cn_ = 0;            // (the context positions already committed to the ring: 0 .. dsd_cn_ - 1)
  int dsd_nloc_ = 0;          // (this shard's output head rows: n_logits())
  // weights / host tensors
  GpuWeight dsd_fc_;
  cl_mem dsd_enc_onorm_ = nullptr, dsd_onorm_ = nullptr, dsd_w2_ = nullptr;  // (w2: this shard's BF16 rows)
  std::vector<float> dsd_conf_h_;  // (conf_proj: E hidden | R markov, host)
  const GgufTensor* dsd_w1_ = nullptr;  // (markov_w1 in the drafter's mapping: R BF16 values a token)
  size_t dsd_w1_rb_ = 0;
  // buffers
  cl_mem dsd_tap_ = nullptr, dsd_tapcat_ = nullptr, dsd_mainx_ = nullptr, dsd_ring_ = nullptr;
  std::vector<cl_mem> dsd_tapsub_;  // (each tap's [W][E] f32 region of dsd_tap_)
  cl_mem dsd_x_ = nullptr, dsd_mixA_ = nullptr, dsd_mixF_ = nullptr, dsd_qa_ = nullptr, dsd_q_ = nullptr,
         dsd_kv_ = nullptr, dsd_kvh_ = nullptr, dsd_att_ = nullptr, dsd_oa_ = nullptr, dsd_ff_ = nullptr,
         dsd_hidden_ = nullptr, dsd_rt_ = nullptr, dsd_markov_g_ = nullptr, dsd_bias_g_ = nullptr,
         dsd_logits_ = nullptr;
  std::vector<float> dsd_logits_h_, dsd_hidden_h_, dsd_markov_h_, dsd_bias_h_;
  // taps / verification
  bool dsd_pend_ = false;  // (a normal forward chunk's taps await dsd_commit_forward at its end)
  int dsd_pend_T_ = 0;
  bool dsd_verify_pending_ = false;  // (a verification pass's taps await dsd_verify_done)
  int dsd_verify_nd_ = 0, dsd_verify_pos0_ = 0;

  // (the drafter's dimensions while it runs: hp's MoE counts change for layer_moe, the experts are whole on every shard)
  struct DsdScope {
    Engine& e;
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp, n_ff_exp_pad;
    float eps, wscale, clamp;
    bool tp_off;
    std::unique_ptr<XCache> xc;
    DsdScope(Engine& en)
        : e(en), n_expert(en.hp.n_expert), n_expert_used(en.hp.n_expert_used), n_ff_exp(en.hp.n_ff_exp),
          n_ff_shexp(en.hp.n_ff_shexp), n_ff_exp_pad(en.hp.n_ff_exp_pad), eps(en.hp.eps), wscale(en.ds_.wscale),
          clamp(en.ds_.clamp), tp_off(en.tp_moe_off_), xc(std::move(en.xc_)) {
      e.hp.n_expert = 128;
      e.hp.n_expert_used = 3;
      e.hp.n_ff_exp = 2304;
      e.hp.n_ff_shexp = 2304;
      e.hp.n_ff_exp_pad = 2304;
      e.hp.eps = 1e-20f;
      e.ds_.wscale = 1.5f;
      e.ds_.clamp = 10.0f;
      e.tp_moe_off_ = true;
    }
    ~DsdScope() {
      e.hp.n_expert = n_expert;
      e.hp.n_expert_used = n_expert_used;
      e.hp.n_ff_exp = n_ff_exp;
      e.hp.n_ff_shexp = n_ff_shexp;
      e.hp.n_ff_exp_pad = n_ff_exp_pad;
      e.hp.eps = eps;
      e.ds_.wscale = wscale;
      e.ds_.clamp = clamp;
      e.tp_moe_off_ = tp_off;
      e.xc_ = std::move(xc);
    }
    DsdScope(const DsdScope&) = delete;
    DsdScope& operator=(const DsdScope&) = delete;
  };

  void dsd_alloc() {
    if (!dsd_on() || dsd_x_) return;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head;
    const int nt = (int)dsd_tl_.size(), nl = (int)dsd_l_.size();
    const int maxB = std::max(dsd_B_, 16);
    const int WR = std::max(dsd_W_, dsd_B_);
    dsd_tap_ = buf((size_t)nt * dsd_W_ * E * 4);
    dsd_tapsub_.assign(nt, nullptr);
    if (dsd_tap_ && !opt.dry) {
      for (int j = 0; j < nt; ++j) {
        cl_buffer_region r{(size_t)j * dsd_W_ * E * 4, (size_t)dsd_W_ * E * 4};
        cl_int err;
        cl_mem m = clCreateSubBuffer(dsd_tap_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
        CL_CHECK(err);
        mems_.push_back(m);
        dsd_tapsub_[j] = m;
      }
    }
    dsd_tapcat_ = buf((size_t)dsd_W_ * nt * E * 4);
    dsd_mainx_ = buf((size_t)dsd_W_ * E * 4);
    dsd_ring_ = buf((size_t)nl * dsd_W_ * D * 4);
    if (dsd_ring_ && !opt.dry) {
      for (int il = 0; il < nl; ++il) {
        cl_buffer_region r{(size_t)il * dsd_W_ * D * 4, (size_t)dsd_W_ * D * 4};
        cl_int err;
        cl_mem m = clCreateSubBuffer(dsd_ring_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
        CL_CHECK(err);
        mems_.push_back(m);
        dsd_l_[il].ring = m;
      }
    }
    dsd_x_ = buf((size_t)dsd_B_ * hp.hc_n * E * 4);
    dsd_mixA_ = buf((size_t)maxB * ds_.MIX * 4);
    dsd_mixF_ = buf((size_t)maxB * ds_.MIX * 4);
    dsd_qa_ = buf((size_t)16 * dsd_QL_ * 4);
    dsd_q_ = buf((size_t)16 * H * D * 4);
    dsd_kv_ = buf((size_t)16 * D * 4);
    dsd_kvh_ = buf((size_t)std::max(16, dsd_W_) * D * 4);
    dsd_att_ = buf((size_t)dsd_G_ * 16 * (H / dsd_G_ * D) * 4);
    dsd_oa_ = buf((size_t)16 * dsd_G_ * dsd_OL_ * 4);
    dsd_ff_ = buf((size_t)16 * E * 4);
    dsd_hidden_ = buf((size_t)16 * E * 4);
    dsd_rt_ = buf((size_t)WR * hp.n_rot * 4);
    dsd_markov_g_ = buf((size_t)dsd_R_ * 4);
    dsd_bias_g_ = buf((size_t)dsd_nloc_ * 4);
    dsd_logits_ = buf((size_t)16 * dsd_nloc_ * 4);
    dsd_logits_h_.assign((size_t)16 * dsd_nloc_, 0.0f);
    dsd_hidden_h_.assign((size_t)16 * E, 0.0f);
    dsd_markov_h_.assign((size_t)dsd_R_, 0.0f);
    dsd_bias_h_.assign((size_t)dsd_nloc_, 0.0f);
    if (!ds_mixp_) ds_mixp_ = buf((size_t)max_chunk * 16 * (ds_.MIX + 1) * 4);
  }

  size_t dsd_ring_bytes() const { return dsd_ ? (size_t)dsd_l_.size() * dsd_W_ * hp.head_dim * 4 : 0; }
  template <class S>
  void dsd_snap_save(S& s) {
    if (!dsd_) return;
    s.dsd_ring = read_buf(dsd_ring_, dsd_ring_bytes());
    s.dsd_cn = dsd_cn_;
  }
  template <class S>
  void dsd_snap_load(S& s) {
    if (!dsd_ || s.dsd_ring.size() != dsd_ring_bytes()) return;
    write_buf(dsd_ring_, s.dsd_ring);
    dsd_cn_ = s.dsd_cn;
  }
  void dsd_reset() {
    if (!dsd_on()) return;
    if (dsd_ring_) fill(dsd_ring_, dsd_ring_bytes());
    dsd_cn_ = 0;
    dsd_pend_ = false;
    dsd_pend_T_ = 0;
    dsd_verify_pending_ = false;
    dsd_verify_nd_ = 0;
    dsd_verify_pos0_ = 0;
  }

  // (cos, sin) of positions p0 .. p0 + n - 1 for the drafter's plain rope (theta 10000), row stride R floats
  // ((R / 2) float2 a row), into dsd_rt_ (ds_rt_[0] is pointed at it while the drafter runs).
  void dsd_upload_rope_table(int p0, int n) {
    const int R = hp.n_rot;
    std::vector<float> tab((size_t)n * R);
    double f[32];
    for (int i = 0; i < R / 2; ++i) f[i] = std::pow(dsd_base0_, -2.0 * i / R);
    for (int r = 0; r < n; ++r) {
      const double p = (double)(p0 + r);
      for (int i = 0; i < R / 2; ++i) {
        tab[(size_t)r * R + 2 * i] = (float)std::cos(p * f[i]);
        tab[(size_t)r * R + 2 * i + 1] = (float)std::sin(p * f[i]);
      }
    }
    if (dsd_rt_ && n > 0)
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_rt_, CL_TRUE, 0, tab.size() * 4, tab.data(), 0, nullptr, nullptr));
  }

  // Target layer il's taps (after Engram, before the HC mix): the last min(T, W) rows of a normal forward chunk
  // (rows 0 .. n - 1 of the tap buffer, committed at the chunk's end), or all T rows of a verification pass (rows
  // 0 .. T - 1; verify_done commits the accepted + anchor rows).
  void dsd_tap_hook(int il, int T) {
    if (!dsd_on() || T <= 0 || il < 0 || il >= (int)dsd_tapidx_.size()) return;
    const int j = dsd_tapidx_[il];
    if (j < 0) return;
    int n, row_off;
    if (spec_) {
      n = T;
      row_off = 0;
    } else {
      n = std::min(T, dsd_W_);
      row_off = T - n;
      dsd_pend_ = true;
      dsd_pend_T_ = T;
    }
    cl_kernel k = kernel("ops", "", "dsd_tap_mean");
    int ro = row_off, EE = hp.n_embd;
    set_args(k, 0, x_, ro, EE, dsd_tapsub_[j]);
    size_t gws[2] = {(size_t)EE, (size_t)n}, lws[2] = {256, 1};
    run("dsd_tap", k, 2, gws, lws);
  }

  void dsd_verify_begin(int T) {
    if (!dsd_on()) return;
    if (dsd_verify_pending_) throw std::logic_error("DSpark: verify while another verification is pending");
    if (T < 1 || T > dsd_W_) throw std::logic_error("DSpark: verification rows out of range");
    dsd_verify_pending_ = true;
    dsd_verify_nd_ = T - 1;
    dsd_verify_pos0_ = pos;
  }

  void dsd_commit_forward(int pos_after) {
    if (!dsd_on()) return;
    if (!dsd_pend_) return;
    const int T = dsd_pend_T_, n = std::min(T, dsd_W_), p0 = pos_after - n;
    dsd_pend_ = false;
    dsd_pend_T_ = 0;
    if (n > 0) dsd_commit_rows(p0, n);
  }

  // Commit rows 0 .. n - 1 of the tap buffers (positions p0 .. p0 + n - 1) to the drafter's context ring: the
  // taps concatenated, fc, enc.output_norm, each layer's attn_kv -> kv norm + RoPE -> the ring slot p % W.
  void dsd_commit_rows(int p0, int n) {
    if (!dsd_on() || n <= 0) return;
    const int E = hp.n_embd, D = hp.head_dim, nt = (int)dsd_tl_.size(), nl = (int)dsd_l_.size();
    DsdScope env(*this);
    struct RtScope {
      Engine& e;
      cl_mem r0;
      int T;
      RtScope(Engine& en, int T_) : e(en), r0(en.ds_rt_[0]), T(en.cur_T_) {
        e.ds_rt_[0] = en.dsd_rt_;
        e.cur_T_ = T_;
      }
      ~RtScope() {
        e.ds_rt_[0] = r0;
        e.cur_T_ = T;
      }
    } rt(*this, n);
    dsd_upload_rope_table(p0, n);
    {
      cl_kernel k = kernel("ops", "", "dsd_concat_taps");
      cl_mem t0 = dsd_tapsub_[0], t1 = nt > 1 ? dsd_tapsub_[1] : t0, t2 = nt > 2 ? dsd_tapsub_[2] : t0,
             t3 = nt > 3 ? dsd_tapsub_[3] : t0;
      int ntt = nt, EE = E, ro = 0;
      set_args(k, 0, t0, t1, t2, t3, ntt, EE, ro, dsd_tapcat_);
      size_t gws[2] = {256, (size_t)n}, lws[2] = {256, 1};
      run("dsd_concat_taps", k, 2, gws, lws);
    }
    const int K = nt * E, Mp = (n + 15) / 16 * 16;
    quant_rows(dsd_tapcat_, K, Mp, n, 1);
    linear("dsd_fc", dsd_fc_, Mp, dsd_mainx_, E, 0, 0, true);
    rmsnorm_quant(dsd_mainx_, 0, dsd_enc_onorm_, E, Mp, n, 1);
    for (int il = 0; il < nl; ++il) {
      DsdLayer& L = dsd_l_[il];
      linear("dsd_kv", L.kv, Mp, dsd_kvh_, D, 0, 0, true);
      ds_norm_rope(dsd_kvh_, dsd_kvh_, D, n, L.kv_norm, 0, 1, 1, 0, 1.0f, 0, false);
      cl_kernel k = kernel("ops", "", "dsd_ring_scatter");
      int W = dsd_W_, DD = D, pp0 = p0, nn = n;
      set_args(k, 0, dsd_kvh_, L.ring, W, DD, pp0, nn);
      size_t gws[2] = {(size_t)D, (size_t)n};
      run("dsd_ring_scatter", k, 2, gws, nullptr);
    }
    dsd_cn_ = p0 + n;
  }

  // verify_done for the drafter: keep the accepted positions' target state, commit the accepted + anchor taps
  // (rows 0 .. accepted of the verification pass) to the ring, and start the next position after them.
  void dsd_verify_done(int accepted) {
    if (!dsd_verify_pending_) throw std::logic_error("DSpark: verify_done without a verification pass");
    const int nd = dsd_verify_nd_, P0 = dsd_verify_pos0_;
    const int a = std::clamp(accepted, 0, nd);
    if (a < nd) ds_spec_rollback(a);
    pos = P0 + a + 1;
    dsd_commit_rows(P0, a + 1);
    dsd_steps_++;
    dsd_drafted_ += (uint64_t)nd;
    dsd_accepted_ += (uint64_t)a;
    dsd_verify_pending_ = false;
    last_drafts_.clear();
  }

  std::vector<int> dsd_draft(int tok, int max_drafts) {
    std::vector<int> drafts;
    if (!dsd_on() || max_drafts <= 0 || tok < 0 || tok >= hp.n_vocab || pos < 0 || pos + 1 >= ctx) return drafts;
    int B = std::min({dsd_B_, max_drafts, ctx - pos - 1});
    if (B <= 0) return drafts;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head, HC = hp.hc_n;
    const int G = dsd_G_, OL = dsd_OL_, QL = dsd_QL_, GK = H / G * D;
    const int Mp = 16;
    DsdScope env(*this);
    struct XScope {
      Engine& e;
      cl_mem xo, r0;
      int T;
      XScope(Engine& en, cl_mem xn, int T_) : e(en), xo(en.x_), r0(en.ds_rt_[0]), T(en.cur_T_) {
        e.x_ = xn;
        e.ds_rt_[0] = en.dsd_rt_;
        e.cur_T_ = T_;
      }
      ~XScope() {
        e.x_ = xo;
        e.ds_rt_[0] = r0;
        e.cur_T_ = T;
      }
    } xs(*this, dsd_x_, B);
    // block rows: token 0 = the anchor, 1 .. B - 1 = the mask token, each as HC copies of the target's token embedding
    const size_t rowb = tok_embd_->nbytes / hp.n_vocab;
    std::vector<float> host((size_t)B * HC * E), row(E);
    for (int t = 0; t < B; ++t) {
      const int id = t == 0 ? tok : dsd_mask_;
      if (id < 0 || id >= hp.n_vocab) throw std::runtime_error("DSpark: mask token out of the vocabulary");
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)id * rowb, E, row.data());
      for (int c = 0; c < HC; ++c)
        std::copy(row.begin(), row.end(), host.begin() + ((size_t)t * HC + c) * E);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_x_, CL_TRUE, 0, host.size() * 4, host.data(), 0, nullptr, nullptr));
    dsd_upload_rope_table(pos, B);
    for (int il = 0; il < (int)dsd_l_.size(); ++il) {
      DsdLayer& L = dsd_l_[il];
      ds_mix(L.hc_fn[0], L.hc_base[0], L.hc_scale[0], B, dsd_mixA_);
      ds_collapse(dsd_mixF_, il == 0 ? 1 : 0, L.attn_norm, 0, B, Mp);
      linear("dsd_q_a", L.q_a, Mp, dsd_qa_, QL, 0, 0, true);
      linear("dsd_kv", L.kv, Mp, dsd_kv_, D, 0, 0, true);
      rmsnorm_quant(dsd_qa_, 0, L.q_a_norm, QL, Mp, B, 1);
      linear("dsd_q_b", L.q_b, Mp, dsd_q_, H * D, 0, 0, true);
      ds_norm_rope(dsd_kv_, dsd_kvh_, D, B, L.kv_norm, 0, 1, 1, 0, 1.0f, 0, false);
      ds_norm_rope(dsd_q_, dsd_q_, D, B * H, nullptr, 0, H, 1, 0, 1.0f, 0, false);
      {
        cl_kernel k = kernel("ops", "", "dsd_attn");
        int W = dsd_W_, pp = pos, BB = B, HH = H, hpg = H / G, MM = Mp;
        set_args(k, 0, dsd_q_, dsd_kvh_, L.ring, L.sinks, dsd_rt_, W, pp, BB, HH, hpg, MM, dsd_att_);
        size_t gws[2] = {(size_t)16 * H, (size_t)B}, lws[2] = {16, 1};
        run("dsd_attn", k, 2, gws, lws);
      }
      for (int g = 0; g < G; ++g) {
        quant_rows(from(dsd_att_, (size_t)g * Mp * GK * 4), GK, Mp, B, 1);
        linear("dsd_out_a", L.out_a[g], Mp, dsd_oa_, G * OL, g * OL, 0, true);
      }
      quant_rows(dsd_oa_, G * OL, Mp, B, 1);
      linear("dsd_out_b", L.out_b, Mp, dsd_ff_, E, 0, 0, true);
      ds_expand(dsd_ff_, dsd_mixA_, B);
      ds_mix(L.hc_fn[1], L.hc_base[1], L.hc_scale[1], B, dsd_mixF_);
      ds_collapse(dsd_mixA_, 0, L.ffn_norm, 0, B, Mp);
      layer_moe(L.moe, B, Mp);
      ds_expand(hco_, dsd_mixF_, B);
    }
    {
      cl_kernel k = kernel("ops", "", "dsd_collapse_raw");
      int EE = E;
      set_args(k, 0, dsd_x_, dsd_mixF_, EE, dsd_hidden_);
      size_t gws[2] = {256, (size_t)B}, lws[2] = {256, 1};
      run("dsd_collapse_raw", k, 2, gws, lws);
    }
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_hidden_, CL_TRUE, 0, (size_t)B * E * 4, dsd_hidden_h_.data(), 0,
                                 nullptr, nullptr));
    rmsnorm_quant(dsd_hidden_, 0, dsd_onorm_, E, Mp, B, 1);
    const int nloc = dsd_nloc_;
    linear("dsd_base", lm_head_, Mp, dsd_logits_, nloc, 0, 0, true);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_logits_, CL_TRUE, 0, (size_t)B * nloc * 4, dsd_logits_h_.data(), 0,
                                 nullptr, nullptr));
    int prev = tok;
    std::vector<float> markov(dsd_R_);
    for (int i = 0; i < B; ++i) {
      dequant_row(dsd_w1_->type, dsd_w1_->data + (size_t)prev * dsd_w1_rb_, dsd_R_, markov.data());
      const float* hid = &dsd_hidden_h_[(size_t)i * E];
      double dot = 0.0;
      for (int j = 0; j < E; ++j) dot += (double)dsd_conf_h_[j] * (double)hid[j];
      for (int j = 0; j < dsd_R_; ++j) dot += (double)dsd_conf_h_[E + j] * (double)markov[j];
      const float conf = (float)(1.0 / (1.0 + std::exp(-dot)));
      if (opt.mtp_min_p > 0.0f && conf < opt.mtp_min_p) break;
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_markov_g_, CL_TRUE, 0, (size_t)dsd_R_ * 4, markov.data(), 0, nullptr,
                                    nullptr));
      gemm::F32In a;
      a.in = dsd_markov_g_, a.ld_in = dsd_R_, a.K = dsd_R_, a.w = dsd_w2_, a.wtype = (int)GGML_BF16, a.N = nloc,
      a.C = dsd_bias_g_, a.ldc = nloc, a.T = 1, a.Mp = 1, a.tiles_from = INT_MAX;
      linear_f32("dsd_markov", a);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_bias_g_, CL_TRUE, 0, (size_t)nloc * 4, dsd_bias_h_.data(), 0,
                                    nullptr, nullptr));
      const float* base = &dsd_logits_h_[(size_t)i * nloc];
      int local_id = 0;
      float local_max = -INFINITY;
      for (int j = 0; j < nloc; ++j) {
        const float v = base[j] + dsd_bias_h_[j];
        if (v > local_max) local_max = v, local_id = j;
      }
      const int d = tp_on() ? mtp_global_argmax(local_max, local_id, false) : local_id;
      if (d < 0 || d >= hp.n_vocab) break;
      drafts.push_back(d);
      prev = d;
    }
    return drafts;
  }

  void load_dspark_ds41(const std::string& path) {
    dsd_f_ = std::make_unique<GgufFile>(path);
    const GgufFile& d = *dsd_f_;
    const std::string arch = d.get_str("general.architecture");
    if (arch != "dflash") throw std::runtime_error("DSpark: " + path + " is not a dflash drafter (" + arch + ")");
    auto I = [&](const std::string& k, int64_t def = -1) { return (int)d.get_int("dflash." + k, def); };
    auto Fl = [&](const std::string& k, double def = 0.0) { return d.get_float("dflash." + k, def); };
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head, R = hp.n_rot;
    const int nl = I("block_count", -1);
    const int dE = I("embedding_length", -1), dF = I("feed_forward_length", -1), dH = I("attention.head_count", -1),
              dHKV = I("attention.head_count_kv", -1), dD = I("attention.key_length", -1),
              dRot = I("rope.dimension_count", -1);
    const double dBase = Fl("rope.freq_base", 0.0), dEps = Fl("attention.layer_norm_rms_epsilon", 0.0);
    const int dQL = I("attention.q_lora_rank", -1), dW = I("attention.sliding_window", -1);
    const int dNE = I("expert_count", -1), dNU = I("expert_used_count", -1), dFExp = I("expert_feed_forward_length", -1),
              dSh = I("expert_shared_count", -1);
    const double dWs = Fl("expert_weights_scale", 0.0), dHcEps = Fl("hyper_connection.epsilon", 0.0);
    const int dG = I("attention.output_group_count", -1), dOL = I("attention.output_lora_rank", -1);
    const int dHC = I("hyper_connection.count", -1), dIt = I("hyper_connection.sinkhorn_iterations", -1);
    const int dBS = I("block_size", -1), dMask = (int)d.get_int("tokenizer.ggml.mask_token_id", -1);
    const int gating = I("expert_gating_func", -1);
    const bool wnorm = I("expert_weights_norm", 0) != 0, spass = I("hyper_connection.single_pass", 0) != 0,
               sfa = I("sample_from_anchor", 0) != 0, hconf = I("has_confidence_head", 0) != 0;
    const auto* ce = d.get_floats("dflash.swiglu_clamp_exp");
    const auto* cs = d.get_floats("dflash.swiglu_clamp_shexp");
    const auto* cr = d.get_ints("dflash.attention.compress_ratios");
    const auto* tl = d.get_ints("dflash.target_layers");
    bool ok = nl == 3 && dE == E && dF == 2304 && dH == 64 && dHKV == 1 && dD == 512 && D == 512 && dRot == 64 &&
              R == 64 && std::fabs(dBase - 10000.0) <= 1e-3 && std::fabs(dEps - 1e-20) <= 1e-25 && dQL == 1280 &&
              dW == 128 && dNE == 128 && dNU == 3 && dFExp == 2304 && dSh == 1 && std::fabs(dWs - 1.5) <= 1e-6 &&
              wnorm && gating == 4 && dHC == 4 && hp.hc_n == 4 && dIt == 20 && std::fabs(dHcEps - 1e-6) <= 1e-12 &&
              spass && dG == 8 && dOL == 1024 && dBS == 5 && sfa && hconf && dMask >= 0 && dMask < hp.n_vocab &&
              ce && cs && (int)ce->size() >= nl && (int)cs->size() >= nl && cr && (int)cr->size() >= nl && tl && !tl->empty() &&
              tl->size() <= 4 && E % 256 == 0 && H % dG == 0;
    if (ok) {
      for (int i = 0; i < nl; ++i) {
        ok = ok && std::fabs((*ce)[i] - 10.0) <= 1e-6 && std::fabs((*cs)[i] - 10.0) <= 1e-6 && (*cr)[i] == 0;
      }
    }
    if (!ok) throw std::runtime_error("DSpark: unsupported drafter " + path + " (not DeepSeek-V4.1-Flash DSpark's shapes)");
    // (the absent tensors of the layouts this engine does not run)
    for (const char* n : {"fc_norm.weight", "joint_proj.weight", "mask_embd.weight", "token_embd.weight",
                          "markov_w2.bias", "conf_proj.bias", "markov_ctx_norm.weight"})
      if (d.find(n)) throw std::runtime_error(std::string("DSpark: unsupported drafter tensor ") + n + " in " + path);

    dsd_B_ = dBS;
    dsd_W_ = dW;
    dsd_R_ = 256;
    dsd_mask_ = dMask;
    dsd_QL_ = dQL;
    dsd_G_ = dG;
    dsd_OL_ = dOL;
    dsd_base0_ = dBase;
    dsd_tl_.clear();
    dsd_tapidx_.assign(hp.n_layer, -1);
    for (int64_t v : *tl) {
      if (v < 0 || v >= hp.n_layer) throw std::runtime_error("DSpark: target layer out of range");
      if (dsd_tapidx_[(int)v] >= 0) throw std::runtime_error("DSpark: duplicate target layer");
      dsd_tapidx_[(int)v] = (int)dsd_tl_.size();
      dsd_tl_.push_back((int)v);
    }
    const int nt = (int)dsd_tl_.size();

    auto load_vec = [&](const std::string& name, int n) -> cl_mem {
      const GgufTensor& t = d.get(name);
      if (t.nelements() != (uint64_t)n || (!t.data && t.nbytes))
        throw std::runtime_error("DSpark: unexpected tensor shape: " + name);
      std::vector<float> v((size_t)n);
      dequant_row(t.type, t.data, n, v.data());
      return buf(v.size() * 4, v.data());
    };
    auto load_w = [&](const std::string& name, int N, int K) -> GpuWeight {
      const GgufTensor& t = mat(d.get(name));
      if ((int)t.dims[0] != K || (int)t.dims[1] != N)
        throw std::runtime_error("DSpark: unexpected tensor shape: " + name);
      if (t.type == GGML_Q8_0 || is_w8_type(t.type))
        return make_weight(t.type, t.data, t.nbytes, N, K, weight_role(name));
      if (float_type(t.type)) {
        std::vector<float> v((size_t)N * K);
        dequant_row(t.type, t.data, (int64_t)N * K, v.data());
        auto q8 = quantize_rows_q8_0(v.data(), N, K);
        return make_weight(GGML_Q8_0, q8.data(), q8.size(), N, K, weight_role(name));
      }
      throw std::runtime_error("DSpark: unsupported weight type for " + name);
    };

    dsd_fc_ = load_w("fc.weight", E, nt * E);
    dsd_enc_onorm_ = load_vec("enc.output_norm.weight", E);
    dsd_onorm_ = load_vec("output_norm.weight", E);
    {
      const GgufTensor& cp = d.get("conf_proj.weight");
      if (cp.nelements() != (uint64_t)(E + dsd_R_))
        throw std::runtime_error("DSpark: unexpected tensor shape: conf_proj.weight");
      dsd_conf_h_.resize((size_t)E + dsd_R_);
      dequant_row(cp.type, cp.data, (int)dsd_conf_h_.size(), dsd_conf_h_.data());
    }
    {
      const GgufTensor& w1 = d.get("markov_w1.weight");
      if (w1.type != GGML_BF16 || w1.dims.size() < 2 || w1.dims[0] != (uint64_t)dsd_R_ ||
          w1.dims[1] != (uint64_t)hp.n_vocab || w1.nbytes != w1.nelements() * 2)
        throw std::runtime_error("DSpark: unexpected tensor shape/type: markov_w1.weight");
      dsd_w1_ = &w1;
      dsd_w1_rb_ = (size_t)(w1.nbytes / w1.dims[1]);
    }
    {
      const GgufTensor& w2 = d.get("markov_w2.weight");
      if (w2.type != GGML_BF16 || w2.dims.size() < 2 || w2.dims[0] != (uint64_t)dsd_R_ ||
          w2.dims[1] != (uint64_t)hp.n_vocab || w2.nbytes != w2.nelements() * 2)
        throw std::runtime_error("DSpark: unexpected tensor shape/type: markov_w2.weight");
      const int nloc = lm_head_.N;
      const int r0 = tp_on() ? (int)tpv_.first : 0, r1 = tp_on() ? (int)tpv_.second : hp.n_vocab;
      const size_t rb2 = (size_t)(w2.nbytes / w2.dims[1]);
      if (nloc <= 0 || r1 - r0 != nloc || rb2 != (size_t)dsd_R_ * 2)
        throw std::runtime_error("DSpark: markov_w2 does not match the output head's vocabulary rows");
      std::vector<uint8_t> slice((size_t)nloc * rb2);
      memcpy(slice.data(), w2.data + (size_t)r0 * rb2, slice.size());
      dsd_w2_ = buf(slice.size(), slice.data());
      dsd_nloc_ = nloc;
    }

    const int F = 2304, Fs = F * dSh, HC = 4, MIX = (2 + HC) * HC, GK = H / dG * D;
    dsd_l_.clear();
    dsd_l_.resize(nl);
    for (int il = 0; il < nl; ++il) {
      DsdLayer& L = dsd_l_[il];
      const std::string p = "blk." + std::to_string(il) + ".";
      L.q_a = load_w(p + "attn_q_a.weight", dQL, E);
      L.q_a_norm = load_vec(p + "attn_q_a_norm.weight", dQL);
      L.q_b = load_w(p + "attn_q_b.weight", H * D, dQL);
      L.kv = load_w(p + "attn_kv.weight", D, E);
      L.kv_norm = load_vec(p + "attn_kv_a_norm.weight", D);
      L.sinks = load_vec(p + "attn_sinks.weight", H);
      L.attn_norm = load_vec(p + "attn_norm.weight", E);
      L.ffn_norm = load_vec(p + "ffn_norm.weight", E);
      L.ebias = load_vec(p + "exp_probs_b.bias", dNE);
      {
        const GgufTensor& t = d.get(p + "attn_output_a.weight");
        if (t.dims.size() < 2 || (int)t.dims[0] != GK || (int)t.dims[1] != dG * dOL ||
            t.nelements() != (uint64_t)GK * dG * dOL)
          throw std::runtime_error("DSpark: unexpected tensor shape: " + t.name);
        const size_t rb = (size_t)(t.nbytes / ((size_t)dG * dOL));
        if (rb * (size_t)dG * dOL != t.nbytes)
          throw std::runtime_error("DSpark: unexpected tensor bytes: " + t.name);
        for (int g = 0; g < dG; ++g) {
          const uint8_t* src = t.data + (size_t)g * dOL * rb;
          if (t.type == GGML_Q8_0 || is_w8_type(t.type)) {
            L.out_a.push_back(make_weight(t.type, src, (size_t)dOL * rb, dOL, GK, weight_role(t.name)));
          } else if (float_type(t.type)) {
            std::vector<float> v((size_t)dOL * GK);
            for (int r = 0; r < dOL; ++r)
              dequant_row(t.type, src + (size_t)r * rb, GK, &v[(size_t)r * GK]);
            auto q8 = quantize_rows_q8_0(v.data(), dOL, GK);
            L.out_a.push_back(make_weight(GGML_Q8_0, q8.data(), q8.size(), dOL, GK, weight_role(t.name)));
          } else {
            throw std::runtime_error("DSpark: unsupported attn_output_a type: " + t.name);
          }
        }
      }
      L.out_b = load_w(p + "attn_output_b.weight", E, dG * dOL);
      for (int b = 0; b < 2; ++b) {
        const std::string q = p + (b ? "hc_ffn" : "hc_attn");
        L.hc_fn[b] = load_vec(q + "_fn.weight", MIX * HC * E);
        L.hc_base[b] = load_vec(q + "_base.weight", MIX);
        L.hc_scale[b] = load_vec(q + "_scale.weight", 3);
      }
      Layer& M = L.moe;
      M.il = il;
      M.dsd = true;
      M.dsd_ebias = L.ebias;
      const int NR = (dNE + 1 + 15) / 16 * 16;
      {
        const GgufTensor& r = d.get(p + "ffn_gate_inp.weight");
        if (r.dims.size() < 2 || (int)r.dims[0] != E || (int)r.dims[1] != dNE)
          throw std::runtime_error("DSpark: unexpected tensor shape: " + r.name);
        std::vector<float> rv((size_t)NR * E, 0.0f);
        dequant_row(r.type, r.data, dNE * E, rv.data());
        M.router_bf16 = buf(rv.size() * 4, rv.data());
        M.router_w32 = true;
      }
      M.gate_sh = load_w(p + "ffn_gate_shexp.weight", Fs, E);
      M.up_sh = load_w(p + "ffn_up_shexp.weight", Fs, E);
      M.down_sh = load_w(p + "ffn_down_shexp.weight", E, Fs);
      const char* names[3] = {"gate", "up", "down"};
      const uint64_t per = (uint64_t)F * E;
      for (int i = 0; i < 3; ++i) {
        const GgufTensor& t = d.get(p + "ffn_" + names[i] + "_exps.weight");
        const uint64_t K = t.dims.empty() ? 0 : t.dims[0], N = t.dims.size() > 1 ? t.dims[1] : 0;
        if (t.dims.size() != 3 || t.dims[2] != (uint64_t)dNE || t.nelements() != per * dNE ||
            K != (uint64_t)(i == 2 ? F : E) || N != (uint64_t)(i == 2 ? E : F) || !is_w8_type(t.type))
          throw std::runtime_error("DSpark: unexpected expert tensor: " + t.name);
        M.ex_type[i] = t.type;
        M.ex_q[i] = upload_padded(t.type, t.data, t.nbytes);
      }
      clFinish(cl_.queue);
    }
    has_mtp = true;
    dsd_ = true;
    clFinish(cl_.queue);
    zlog::eprintf("inferzero: DeepSeek-V4.1 DSpark drafter %s: %d layers, taps %d,%d,%d, %d drafts, window %d, %d "
                  "vocabulary rows a GPU\n",
                  path.c_str(), nl, dsd_tl_[0], nt > 1 ? dsd_tl_[1] : -1, nt > 2 ? dsd_tl_[2] : -1, dsd_B_, dsd_W_,
                  dsd_nloc_);
  }
