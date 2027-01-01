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
// the Markov chain (markov_w1 [R][vocab] host, markov_w2 [R][vocab] BF16, the owner's full-vocabulary output head)
// biases each slot's logits, the confidence head (conf_proj: hidden | markov) truncates the block from the front
// when below opt.mtp_min_p, and the argmax drafts are returned.
// Verified drafts are the target's ordinary verify(): the taps of rows pos .. pos + accepted are committed to the
// ring. On a tensor split the drafter runs on the owner GPU only (rank 0); its weights/ring persist there and its
// draft IDs are passed to every shard as the verify() input, with no per-draft TpComm broadcast.

 public:
  bool dsd_on() const { return hp.ds41 && dsd_; }
  // (WP5: a sampled server request decodes without drafts; switch the drafter's taps, commits and draft work
  //  off for that request so the loaded drafter does not tax the target's prompt/generation.  Logits are unchanged.)
  bool dsd_runtime_enabled() const { return dsd_runtime_; }
  void dsd_set_runtime(bool on) { dsd_runtime_ = on; }
  // (Phase 6: the owner GPU can draw stochastic draft tokens with their proposal distributions q_ids/q_p)
  bool dsd_sampled_ok() const { return dsd_on() && dsd_gpu_head_ && dsd_owner(); }
  // The proposal support of draft row i of the last owner draft (normalized probabilities; empty when none)
  void dsd_last_qrow(size_t i, std::vector<std::pair<int, float>>& out) const {
    out.clear();
    if (!dsd_on() || !dsd_owner() || i >= dsd_last_qn_) return;
    const int* ids = &dsd_last_qids_[i * 64];
    const float* pp = &dsd_last_qp_[i * 64];
    for (int j = 0; j < 64; ++j)
      if (ids[j] >= 0 && pp[j] > 0.0f) out.emplace_back(ids[j], pp[j]);
  }
  uint64_t dsd_drafted_ = 0, dsd_accepted_ = 0, dsd_steps_ = 0;
  uint64_t dsd_policy_rounds_ = 0, dsd_policy_nodraft_ = 0;
  void dsd_stats_reset() {
    dsd_drafted_ = dsd_accepted_ = dsd_steps_ = 0;
    dsd_policy_rounds_ = dsd_policy_nodraft_ = 0;
    dsd_policy_reset();
  }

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
  // (4GPU: only GPU 0 owns the drafter weights, ring and head; the other shards only receive the draft IDs)
  bool dsd_owner() const { return opt.tp_size <= 1 || opt.tp_rank == 0; }
  std::vector<DsdLayer> dsd_l_;
  std::vector<int> dsd_tl_;      // (the target layers whose residual means feed fc, in order)
  std::vector<int> dsd_tapidx_;  // (target layer -> tap index, -1 elsewhere)
  int dsd_B_ = 5, dsd_W_ = 128, dsd_R_ = 256, dsd_mask_ = 128799;
  int dsd_QL_ = 1280, dsd_G_ = 8, dsd_OL_ = 1024, dsd_F_ = 2304;
  int dsd_keep_ = 32;         // (routed experts kept a stage; ARC_DSD_KEEP, 128 = the whole drafter)
  size_t dsd_weight_bytes_ = 0;
  bool dsd_policy_on_ = true, dsd_policy_timed_ = true;
  double dsd_policy_margin_ = 0.05;
  DsdDraftPolicy dsd_policy_;
  void dsd_policy_reset() {
    dsd_policy_ = DsdDraftPolicy(std::clamp(dsd_B_, 1, 5) + 1, dsd_policy_margin_, dsd_policy_timed_, 1.0, true);
    dsd_round_active_ = false;
    dsd_round_drafted_ = false;
    dsd_round_t_ = 1;
    dsd_round_chance_.clear();
  }
  bool dsd_runtime_ = true;
  bool dsd_round_active_ = false, dsd_round_drafted_ = false;
  int dsd_round_t_ = 1;
  std::vector<float> dsd_round_chance_;
  std::chrono::steady_clock::time_point dsd_round_t0_;
  double dsd_base0_ = 10000.0;
  int dsd_cn_ = 0;            // (the context positions already committed to the ring: 0 .. dsd_cn_ - 1)
  int dsd_nloc_ = 0;          // (this shard's output head rows: n_logits())
  // weights / host tensors
  GpuWeight dsd_fc_;
  GpuWeight dsd_head_;  // (owner's full-vocabulary head for the drafter; not the target's vocabulary slice)
  cl_mem dsd_enc_onorm_ = nullptr, dsd_onorm_ = nullptr, dsd_w2_ = nullptr;  // (owner: full BF16 markov_w2)
  std::vector<float> dsd_conf_h_;  // (conf_proj: E hidden | R markov, host fallback)
  const GgufTensor* dsd_w1_ = nullptr;  // (markov_w1 in the drafter's mapping: R BF16 values a token)
  size_t dsd_w1_rb_ = 0;
  bool dsd_gpu_head_ = true;  // (ARC_DSD_GPU_HEAD=0: the old host Markov/confidence/argmax chain, for comparison)
  cl_mem dsd_w1_g_ = nullptr, dsd_conf_g_ = nullptr;  // (w1 full BF16 table and conf weights on the GPU)
  // (Phase 6: stochastic draft head buffers and the proposal support of the last owner draft)
  cl_mem dsd_qid_g_ = nullptr, dsd_qp_g_ = nullptr, dsd_cv_g_ = nullptr, dsd_ci_g_ = nullptr;
  std::vector<int> dsd_last_qids_;
  std::vector<float> dsd_last_qp_;
  size_t dsd_last_qn_ = 0;
  float dsd_draw_temp_ = 0.0f, dsd_draw_top_p_ = 1.0f, dsd_draw_min_p_ = 0.0f;
  int dsd_draw_top_k_ = 64;
  uint64_t dsd_draw_seed_ = 0;
  // buffers
  cl_mem dsd_tap_ = nullptr, dsd_tapcat_ = nullptr, dsd_mainx_ = nullptr, dsd_ring_ = nullptr;
  std::vector<cl_mem> dsd_tapsub_;  // (each tap's [W][E] f32 region of dsd_tap_)
  cl_mem dsd_x_ = nullptr, dsd_x_mask_g_ = nullptr, dsd_mixA_ = nullptr, dsd_mixF_ = nullptr, dsd_qa_ = nullptr, dsd_q_ = nullptr,
         dsd_kv_ = nullptr, dsd_kvh_ = nullptr, dsd_att_ = nullptr, dsd_oa_ = nullptr, dsd_ff_ = nullptr,
         dsd_hidden_ = nullptr, dsd_rt_ = nullptr, dsd_markov_g_ = nullptr, dsd_bias_g_ = nullptr,
         dsd_logits_ = nullptr, dsd_conf_out_g_ = nullptr, dsd_arg_id_g_ = nullptr, dsd_arg_val_g_ = nullptr,
         dsd_tok_g_ = nullptr, dsd_row_g_ = nullptr;
  std::vector<float> dsd_logits_h_, dsd_hidden_h_, dsd_markov_h_, dsd_bias_h_;
  // (WP6: the mask rows are uploaded once, the anchor row and RoPE table use reused host staging)
  bool dsd_mask_ready_ = false;
  std::vector<float> dsd_x_anchor_h_, dsd_x_mask_h_, dsd_row_h_, dsd_rope_h_;
  int* dsd_ids_hp_ = nullptr;    // (pinned staging: the draft IDs / confidences / proposals, read once)
  float* dsd_conf_hp_ = nullptr;
  int* dsd_qid_hp_ = nullptr;
  float* dsd_qp_hp_ = nullptr;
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
    bool tp_off, basalt;
    std::unique_ptr<XCache> xc;
    DsdScope(Engine& en)
        : e(en), n_expert(en.hp.n_expert), n_expert_used(en.hp.n_expert_used), n_ff_exp(en.hp.n_ff_exp),
          n_ff_shexp(en.hp.n_ff_shexp), n_ff_exp_pad(en.hp.n_ff_exp_pad), eps(en.hp.eps), wscale(en.ds_.wscale),
          clamp(en.ds_.clamp), tp_off(en.tp_moe_off_), basalt(en.hp.basalt), xc(std::move(en.xc_)) {
      e.hp.n_expert = e.dsd_keep_;
      e.hp.n_expert_used = 3;
      e.hp.n_ff_exp = e.dsd_F_;
      e.hp.n_ff_shexp = e.dsd_F_;
      e.hp.n_ff_exp_pad = e.dsd_F_;
      e.hp.eps = 1e-20f;
      e.ds_.wscale = 1.5f;
      e.ds_.clamp = 10.0f;
      e.tp_moe_off_ = true;
      e.hp.basalt = false;  // (the drafter's own Q8 routed experts, not the target's .basalt STQ blobs)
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
      e.hp.basalt = basalt;
      e.xc_ = std::move(xc);
    }
    DsdScope(const DsdScope&) = delete;
    DsdScope& operator=(const DsdScope&) = delete;
  };

  void dsd_alloc() {
    if (!dsd_on() || !dsd_owner() || dsd_x_) return;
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
    if (dsd_B_ > 1) dsd_x_mask_g_ = buf((size_t)(dsd_B_ - 1) * hp.hc_n * E * 4);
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
    dsd_conf_out_g_ = buf(16 * 4);
    dsd_arg_id_g_ = buf(16 * 4);
    dsd_arg_val_g_ = buf(16 * 4);
    dsd_tok_g_ = buf(4);
    dsd_row_g_ = buf((size_t)E * 4);
    dsd_qid_g_ = buf((size_t)16 * 64 * 4);
    dsd_qp_g_ = buf((size_t)16 * 64 * 4);
    dsd_cv_g_ = buf((size_t)32 * 64 * 4);
    dsd_ci_g_ = buf((size_t)32 * 64 * 4);
    if (!dsd_ids_hp_) {
      dsd_ids_hp_ = (int*)zrt::host_alloc(16 * 4);
      dsd_conf_hp_ = (float*)zrt::host_alloc(16 * 4);
      dsd_qid_hp_ = (int*)zrt::host_alloc((size_t)16 * 64 * 4);
      dsd_qp_hp_ = (float*)zrt::host_alloc((size_t)16 * 64 * 4);
      host_ptrs_.push_back(dsd_ids_hp_);
      host_ptrs_.push_back(dsd_conf_hp_);
      host_ptrs_.push_back(dsd_qid_hp_);
      host_ptrs_.push_back(dsd_qp_hp_);
    }
    dsd_logits_h_.assign((size_t)16 * dsd_nloc_, 0.0f);
    dsd_hidden_h_.assign((size_t)16 * E, 0.0f);
    dsd_markov_h_.assign((size_t)dsd_R_, 0.0f);
    dsd_bias_h_.assign((size_t)dsd_nloc_, 0.0f);
    dsd_x_anchor_h_.resize((size_t)hp.hc_n * E);
    dsd_row_h_.resize((size_t)E);
    dsd_rope_h_.resize((size_t)dsd_B_ * hp.n_rot);
    dsd_x_mask_h_.clear();
    dsd_mask_ready_ = false;
    if (!ds_mixp_) ds_mixp_ = buf((size_t)max_chunk * 16 * (ds_.MIX + 1) * 4);
  }

  size_t dsd_ring_bytes() const {
    return dsd_ && dsd_owner() ? (size_t)dsd_l_.size() * dsd_W_ * hp.head_dim * 4 : 0;
  }
  template <class S>
  void dsd_snap_save(S& s) {
    if (!dsd_ || !dsd_owner()) return;
    s.dsd_ring = read_buf(dsd_ring_, dsd_ring_bytes());
    s.dsd_cn = dsd_cn_;
  }
  template <class S>
  void dsd_snap_load(S& s) {
    if (!dsd_ || !dsd_owner() || s.dsd_ring.size() != dsd_ring_bytes()) return;
    write_buf(dsd_ring_, s.dsd_ring);
    dsd_cn_ = s.dsd_cn;
  }
  void dsd_reset() {
    if (!dsd_on() || !dsd_owner()) return;
    if (dsd_ring_) fill(dsd_ring_, dsd_ring_bytes());
    dsd_cn_ = 0;
    dsd_pend_ = false;
    dsd_pend_T_ = 0;
    dsd_verify_pending_ = false;
    dsd_verify_nd_ = 0;
    dsd_verify_pos0_ = 0;
    dsd_policy_reset();
  }

  // (cos, sin) of positions p0 .. p0 + n - 1 for the drafter's plain rope (theta 10000), row stride R floats
  // ((R / 2) float2 a row), into dsd_rt_ (ds_rt_[0] is pointed at it while the drafter runs).
  void dsd_upload_rope_table(int p0, int n, bool wait = true) {
    const int R = hp.n_rot;
    if ((int)dsd_rope_h_.size() < n * R) dsd_rope_h_.resize((size_t)n * R);
    float* tab = dsd_rope_h_.data();
    static const std::vector<double> f = [&] {
      std::vector<double> v(32);
      for (int i = 0; i < hp.n_rot / 2; ++i) v[(size_t)i] = std::pow(10000.0, -2.0 * i / hp.n_rot);
      return v;
    }();
    for (int r = 0; r < n; ++r) {
      const double p = (double)(p0 + r);
      for (int i = 0; i < R / 2; ++i) {
        tab[(size_t)r * R + 2 * i] = (float)std::cos(p * f[(size_t)i]);
        tab[(size_t)r * R + 2 * i + 1] = (float)std::sin(p * f[(size_t)i]);
      }
    }
    if (dsd_rt_ && n > 0)
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_rt_, wait ? CL_TRUE : CL_FALSE, 0, (size_t)n * R * 4, tab, 0, nullptr,
                                    nullptr));
  }

  // Target layer il's taps (after Engram, before the HC mix): the last min(T, W) rows of a normal forward chunk
  // (rows 0 .. n - 1 of the tap buffer, committed at the chunk's end), or all T rows of a verification pass (rows
  // 0 .. T - 1; verify_done commits the accepted + anchor rows).
  void dsd_tap_hook(int il, int T) {
    if (!dsd_on() || !dsd_owner() || !dsd_runtime_ || T <= 0 || il < 0 || il >= (int)dsd_tapidx_.size()) return;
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
    if (!dsd_on() || !dsd_owner() || !dsd_runtime_) return;
    if (!dsd_pend_) return;
    const int T = dsd_pend_T_, n = std::min(T, dsd_W_), p0 = pos_after - n;
    dsd_pend_ = false;
    dsd_pend_T_ = 0;
    if (n > 0) dsd_commit_rows(p0, n);
  }

  // Commit rows 0 .. n - 1 of the tap buffers (positions p0 .. p0 + n - 1) to the drafter's context ring: the
  // taps concatenated, fc, enc.output_norm, each layer's attn_kv -> kv norm + RoPE -> the ring slot p % W.
  void dsd_commit_rows(int p0, int n) {
    if (!dsd_on() || !dsd_owner() || n <= 0) return;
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
    if (!dsd_on()) return;
    if (!dsd_verify_pending_) throw std::logic_error("DSpark: verify_done without a verification pass");
    const int nd = dsd_verify_nd_, P0 = dsd_verify_pos0_;
    const int a = std::clamp(accepted, 0, nd);
    const bool own = dsd_owner();
    if (own && dsd_policy_on_ && dsd_round_active_) {
      const double round_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dsd_round_t0_).count();
      const int t = std::clamp(dsd_round_t_, 1, dsd_policy_.max_t());
      const bool drafted = dsd_round_drafted_;
      const float* chance = drafted && t > 1 && (int)dsd_round_chance_.size() >= t - 1 ? dsd_round_chance_.data() : nullptr;
      dsd_policy_.observe_round(drafted, drafted, t, a + 1, round_ms);
      dsd_policy_.observe_window(chance, drafted ? t : 1, drafted && t > 1 ? std::min(a, t - 1) : 0, round_ms);
      if (drafted && t > 1)
        ++dsd_policy_rounds_;
      else if (!drafted)
        ++dsd_policy_nodraft_;
      dsd_round_active_ = false;
    }
    // (all shards roll back the target state and advance pos; only the owner keeps the drafter's ring and stats)
    if (a < nd) ds_spec_rollback(a);
    pos = P0 + a + 1;
    if (own) {
      dsd_commit_rows(P0, a + 1);
      dsd_steps_++;
      dsd_drafted_ += (uint64_t)nd;
      dsd_accepted_ += (uint64_t)a;
    }
    dsd_verify_pending_ = false;
    last_drafts_.clear();
  }

  std::vector<int> dsd_draft(int tok, int max_drafts, const MtpDrawSpec* draw = nullptr) {
    if (!dsd_on()) return {};
    // Drafting stays on the owner GPU. The caller distributes these IDs as the verify() input (the served mirror
    // passes shard 0's drafts to every shard; TpEngine::draft_verify / draft_step do the same), so no per-draft
    // TpComm broadcast or barrier is needed here.
    return dsd_owner() ? dsd_draft_owner(tok, max_drafts, draw) : std::vector<int>();
  }

  std::vector<int> dsd_draft_owner(int tok, int max_drafts, const MtpDrawSpec* draw = nullptr) {
    std::vector<int> drafts;
    dsd_last_qn_ = 0;
    dsd_last_qids_.clear();
    dsd_last_qp_.clear();
    if (!dsd_on() || !dsd_owner() || !dsd_runtime_ || max_drafts <= 0 || tok < 0 || tok >= hp.n_vocab ||
        pos < 0 || pos + 1 >= ctx)
      return drafts;
    const bool want_stoch = draw && draw->temperature > 0.0f;
    const bool stochastic = want_stoch && dsd_gpu_head_;
    if (want_stoch && !stochastic) return drafts;  // (sampled drafting needs the GPU head: tools/server_chat.h waits)
    if (stochastic) {
      dsd_draw_temp_ = draw->temperature;
      dsd_draw_top_p_ = draw->top_p;
      dsd_draw_min_p_ = draw->min_p;
      dsd_draw_top_k_ = draw->top_k;
      dsd_draw_seed_ = draw->seed;
    }
    // (the block always runs full dsd_B_ rows, as Basalt's kT: only the number of head rows read is limited)
    const int n_out = std::min({dsd_B_, max_drafts, ctx - pos - 1});
    if (n_out <= 0) return drafts;
    const int B = dsd_B_;
    const bool use_policy = dsd_policy_on_;
    if (use_policy) {
      dsd_round_active_ = true;
      dsd_round_drafted_ = false;
      dsd_round_t_ = 1;
      dsd_round_chance_.clear();
      dsd_round_t0_ = std::chrono::steady_clock::now();
      if (!dsd_policy_.draft_next()) return drafts;
      dsd_round_drafted_ = true;
    }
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
    // block rows: token 0 = the anchor, 1 .. B - 1 = the mask token, each as HC copies of the target's token embedding.
    // (WP6: the mask rows are uploaded once into dsd_x_mask_g_; the drafter block's ds_expand overwrites dsd_x_ in
    //  place, so each draft copies the mask rows back on the GPU and uploads only the changing anchor row)
    const size_t rowb = tok_embd_->nbytes / hp.n_vocab;
    const size_t anchor_n = (size_t)HC * E;
    if (dsd_x_anchor_h_.size() != anchor_n) dsd_x_anchor_h_.resize(anchor_n);
    if (dsd_row_h_.size() != (size_t)E) dsd_row_h_.resize((size_t)E);
    if (!dsd_mask_ready_) {
      if (dsd_B_ > 1) {
        if (dsd_mask_ < 0 || dsd_mask_ >= hp.n_vocab) throw std::runtime_error("DSpark: mask token out of the vocabulary");
        dsd_x_mask_h_.resize((size_t)(dsd_B_ - 1) * anchor_n);
        dequant_row(tok_embd_->type, tok_embd_->data + (size_t)dsd_mask_ * rowb, E, dsd_row_h_.data());
        for (int t = 1; t < dsd_B_; ++t)
          for (int c = 0; c < HC; ++c)
            std::copy(dsd_row_h_.begin(), dsd_row_h_.end(), dsd_x_mask_h_.begin() + ((size_t)(t - 1) * HC + c) * E);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_x_mask_g_, CL_TRUE, 0, dsd_x_mask_h_.size() * 4,
                                      dsd_x_mask_h_.data(), 0, nullptr, nullptr));
      }
      dsd_mask_ready_ = true;
    }
    dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tok * rowb, E, dsd_row_h_.data());
    // (upload the anchor once; the GPU replicates it into the HC streams of block row 0. The write is asynchronous:
    //  the in-order queue runs dsd_fill_anchor after it, and the draft's final read waits for the whole queue)
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_row_g_, CL_FALSE, 0, (size_t)E * 4, dsd_row_h_.data(), 0, nullptr,
                                  nullptr));
    {
      cl_kernel k = kernel("ops", "", "dsd_fill_anchor");
      int EE = E;
      set_args(k, 0, dsd_x_, dsd_row_g_, EE);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)HC}, lws[2] = {256, 1};
      run("dsd_fill_anchor", k, 2, gws, lws);
    }
    if (B > 1) {
      cl_kernel k = kernel("ops", "", "dsd_fill_mask");
      int EE = E, row0 = HC;
      set_args(k, 0, dsd_x_, dsd_x_mask_g_, EE, row0);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)(B - 1) * HC}, lws[2] = {256, 1};
      run("dsd_fill_mask", k, 2, gws, lws);
    }
    dsd_upload_rope_table(pos, B, false);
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
      // (the last stage's rows >= n_out feed only the unused output rows of the head; skip their FFN/MoE work)
      const int live = il == (int)dsd_l_.size() - 1 ? n_out : B;
      ds_collapse(dsd_mixA_, 0, L.ffn_norm, 0, live, Mp);
      layer_moe(L.moe, live, Mp);
      ds_expand(hco_, dsd_mixF_, live);
    }
    {
      cl_kernel k = kernel("ops", "", "dsd_collapse_raw");
      int EE = E;
      set_args(k, 0, dsd_x_, dsd_mixF_, EE, dsd_hidden_);
      size_t gws[2] = {256, (size_t)B}, lws[2] = {256, 1};
      run("dsd_collapse_raw", k, 2, gws, lws);
    }
    if (!dsd_gpu_head_)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_hidden_, CL_TRUE, 0, (size_t)B * E * 4, dsd_hidden_h_.data(), 0,
                                   nullptr, nullptr));
    rmsnorm_quant(dsd_hidden_, 0, dsd_onorm_, E, Mp, B, 1);
    const int nloc = dsd_nloc_;
    linear("dsd_base", dsd_head_, Mp, dsd_logits_, nloc, 0, 0, true);
    int prev = tok;
    std::vector<float> confs;
    confs.reserve(n_out);
    if (dsd_gpu_head_) {
      // (WP2: Markov row, confidence and argmax stay on the GPU; the Markov chain runs over the rows on the device
      //  and only the draft IDs and confidences come back once, with no host sync per draft row. Phase 6: for a
      //  sampled request the argmax kernel is replaced by the stochastic proposal sampler, which draws the draft
      //  token from q and writes q_ids/q_p; the Markov chain stays on the device through tokp[0].)
      cl_kernel kg = kernel("ops", "", "dsd_markov_gather");
      cl_kernel ka = stochastic ? nullptr : kernel("ops", "", "dsd_argmax_bias");
      cl_kernel ksp = stochastic ? kernel("ops", "", "dsd_sample_part") : nullptr;
      cl_kernel ksm = stochastic ? kernel("ops", "", "dsd_sample_merge") : nullptr;
      const int kq = stochastic ? std::clamp(dsd_draw_top_k_ > 0 ? std::min(dsd_draw_top_k_, 64) : 64, 1, 64) : 0;
      const int tk0 = prev;
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsd_tok_g_, CL_FALSE, 0, 4, &tk0, 0, nullptr, nullptr));
      for (int i = 0; i < n_out; ++i) {
        int RR = dsd_R_, EE = E, rw = i;
        set_args(kg, 0, dsd_w1_g_, dsd_tok_g_, RR, EE, dsd_conf_g_, dsd_hidden_, rw, dsd_markov_g_, dsd_conf_out_g_,
                 i);
        size_t g1 = 256, l1 = 256;
        run("dsd_conf", kg, 1, &g1, &l1);
        gemm::F32In a;
        a.in = dsd_markov_g_, a.ld_in = dsd_R_, a.K = dsd_R_, a.w = dsd_w2_, a.wtype = (int)GGML_BF16, a.N = nloc,
        a.C = dsd_bias_g_, a.ldc = nloc, a.T = 1, a.Mp = 1, a.tiles_from = INT_MAX;
        linear_f32("dsd_markov", a);
        if (stochastic) {
          int rbase = i, NL = nloc, NB = 32, KQ = kq;
          set_args(ksp, 0, dsd_logits_, dsd_bias_g_, rbase, NL, NB, KQ, dsd_cv_g_, dsd_ci_g_);
          size_t gp = (size_t)NB * 256, lp = 256;
          run("dsd_sample_part", ksp, 1, &gp, &lp);
          float tf = dsd_draw_temp_, tpf = dsd_draw_top_p_, mpf = dsd_draw_min_p_;
          uint64_t sd = dsd_draw_seed_;
          int pp = pos, stp = i, qr = i;
          set_args(ksm, 0, dsd_cv_g_, dsd_ci_g_, NB, NL, KQ, tf, tpf, mpf, sd, pp, stp, qr, dsd_qid_g_, dsd_qp_g_,
                   dsd_arg_id_g_, qr, dsd_tok_g_);
          size_t gm = 256, lm = 256;
          run("dsd_sample_merge", ksm, 1, &gm, &lm);
        } else {
          int rarg = i, NL = nloc;
          set_args(ka, 0, dsd_logits_, rarg, NL, dsd_bias_g_, dsd_arg_id_g_, i, dsd_tok_g_, dsd_arg_val_g_, i);
          run("dsd_argmax", ka, 1, &g1, &l1);
        }
      }
      std::vector<int> ids_h;
      std::vector<float> confs_h;
      std::vector<int> qids_h;
      std::vector<float> qps_h;
      // (one wait: all the head's outputs read into pinned staging, then a single finish)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_arg_id_g_, CL_FALSE, 0, (size_t)n_out * 4, dsd_ids_hp_, 0, nullptr,
                                   nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_conf_out_g_, CL_FALSE, 0, (size_t)n_out * 4, dsd_conf_hp_, 0, nullptr,
                                   nullptr));
      if (stochastic) {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_qid_g_, CL_FALSE, 0, (size_t)n_out * 64 * 4, dsd_qid_hp_, 0, nullptr,
                                     nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_qp_g_, CL_FALSE, 0, (size_t)n_out * 64 * 4, dsd_qp_hp_, 0, nullptr,
                                     nullptr));
      }
      CL_CHECK(clFinish(cl_.queue));
      ids_h.assign(dsd_ids_hp_, dsd_ids_hp_ + n_out);
      confs_h.assign(dsd_conf_hp_, dsd_conf_hp_ + n_out);
      if (stochastic) {
        qids_h.assign(dsd_qid_hp_, dsd_qid_hp_ + (size_t)n_out * 64);
        qps_h.assign(dsd_qp_hp_, dsd_qp_hp_ + (size_t)n_out * 64);
      }
      for (int i = 0; i < n_out; ++i) {
        const float conf = confs_h[(size_t)i];
        if (opt.mtp_min_p > 0.0f && conf < opt.mtp_min_p) break;
        const int d = ids_h[(size_t)i];  // (owner has the full vocabulary; no per-draft TP argmax)
        if (d < 0 || d >= hp.n_vocab) break;
        drafts.push_back(d);
        confs.push_back(conf);
        if (stochastic) {
          dsd_last_qids_.insert(dsd_last_qids_.end(), qids_h.begin() + (size_t)i * 64,
                                qids_h.begin() + (size_t)(i + 1) * 64);
          dsd_last_qp_.insert(dsd_last_qp_.end(), qps_h.begin() + (size_t)i * 64, qps_h.begin() + (size_t)(i + 1) * 64);
        }
      }
    } else {
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsd_logits_, CL_TRUE, 0, (size_t)B * nloc * 4, dsd_logits_h_.data(), 0,
                                   nullptr, nullptr));
      std::vector<float> markov(dsd_R_);
      for (int i = 0; i < n_out; ++i) {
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
        const int d = local_id;  // (owner has the full vocabulary; no per-draft TP argmax)
        if (d < 0 || d >= hp.n_vocab) break;
        drafts.push_back(d);
        confs.push_back(conf);
        prev = d;
      }
    }
    if (use_policy) {
      const int n = (int)drafts.size();
      const int t = n > 0 ? std::min(dsd_policy_.window(confs.data(), n), n + 1) : 1;
      if (t <= 1) {
        drafts.clear();
        confs.clear();
        dsd_round_t_ = 1;
      } else {
        drafts.resize((size_t)(t - 1));
        confs.resize((size_t)(t - 1));
        dsd_round_t_ = t;
      }
      dsd_round_chance_ = std::move(confs);
    }
    if (stochastic) {
      dsd_last_qn_ = drafts.size();
      dsd_last_qids_.resize(drafts.size() * 64);
      dsd_last_qp_.resize(drafts.size() * 64);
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
    const bool tiny = getenv("ARC_DSD_TINY") && atoi(getenv("ARC_DSD_TINY")) != 0;
    bool ok = nl == 3 && dE == E && dD == 512 && D == 512 && dRot == 64 && R == 64 &&
              std::fabs(dBase - 10000.0) <= 1e-3 && std::fabs(dEps - 1e-20) <= 1e-25 && dNU == 3 && dSh == 1 &&
              std::fabs(dWs - 1.5) <= 1e-6 && wnorm && gating == 4 && dHC == 4 && hp.hc_n == 4 && dIt == 20 &&
              std::fabs(dHcEps - 1e-6) <= 1e-12 && spass && dBS == 5 && sfa && hconf && dMask >= 0 && dMask < hp.n_vocab &&
              ce && cs && (int)ce->size() >= nl && (int)cs->size() >= nl && cr && (int)cr->size() >= nl && tl && !tl->empty() &&
              tl->size() <= 4 && E % 256 == 0 && dG > 0 && H % dG == 0 && dF > 0;
    if (ok && tiny) {
      // (ARC_DSD_TINY=1: a small synthetic DSpark drafter from make_tiny_deepseek41 --dspark, same kernels and
      //  block shape, small widths; the real model's exact shape check stays the default)
      ok = dF == dFExp && dF % 256 == 0 && dH == H && dHKV == 1 && dQL > 0 && dQL % 256 == 0 && dW > 0 && dNE > 0 &&
           dOL > 0 && (dG * dOL) % 256 == 0;
    } else if (ok) {
      ok = dF == 2304 && dH == 64 && dHKV == 1 && dQL == 1280 && dW == 128 && dNE == 128 && dFExp == 2304 &&
           dG == 8 && dOL == 1024;
    }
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
    dsd_F_ = dF;
    dsd_tl_.clear();
    dsd_tapidx_.assign(hp.n_layer, -1);
    for (int64_t v : *tl) {
      if (v < 0 || v >= hp.n_layer) throw std::runtime_error("DSpark: target layer out of range");
      if (dsd_tapidx_[(int)v] >= 0) throw std::runtime_error("DSpark: duplicate target layer");
      dsd_tapidx_[(int)v] = (int)dsd_tl_.size();
      dsd_tl_.push_back((int)v);
    }
    const int nt = (int)dsd_tl_.size();
    if (!dsd_owner()) {
      // (4GPU: only GPU 0 loads the drafter; the other shards just know DSpark is active and receive draft IDs)
      has_mtp = true;
      dsd_ = true;
      return;
    }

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
    if (opt.tp_size <= 1 && lm_head_.N == hp.n_vocab) {
      dsd_head_ = lm_head_;  // (one GPU: the target's head already holds every vocabulary row)
    } else {
      const GgufTensor& lt = f_.find("output.weight") ? f_.get("output.weight") : *tok_embd_;
      if (lt.dims.size() < 2 || (int)lt.dims[0] != E || (int)lt.dims[1] != hp.n_vocab)
        throw std::runtime_error("DSpark: the output head does not match the drafter's vocabulary");
      const int V = hp.n_vocab;
      dsd_head_.N = V;
      dsd_head_.K = E;
      const uint32_t ht = lt.type;
      if (ht == GGML_F32 || ht == GGML_F16 || ht == GGML_BF16 || ht == GGML_MXFP8 || ht == GGML_MXFP8_BASALT) {
        auto q8 = requant_rows_q8_0(ht, lt.data, lt.nbytes / (size_t)V, V, E);
        dsd_head_.type = GGML_Q8_0;
        dsd_head_.raw = upload_padded(GGML_Q8_0, q8.data(), q8.size());
      } else {
        dsd_head_.type = ht;
        dsd_head_.raw = upload_padded(ht, lt.data, lt.nbytes);
      }
      dsd_head_.host = up_host_;
    }
    {
      const GgufTensor& cp = d.get("conf_proj.weight");
      if (cp.nelements() != (uint64_t)(E + dsd_R_))
        throw std::runtime_error("DSpark: unexpected tensor shape: conf_proj.weight");
      dsd_conf_h_.resize((size_t)E + dsd_R_);
      dequant_row(cp.type, cp.data, (int)dsd_conf_h_.size(), dsd_conf_h_.data());
    }
    dsd_gpu_head_ = !getenv("ARC_DSD_GPU_HEAD") || atoi(getenv("ARC_DSD_GPU_HEAD")) != 0;
    dsd_policy_on_ = !getenv("ARC_DSD_POLICY") || atoi(getenv("ARC_DSD_POLICY")) != 0;
    dsd_policy_timed_ = !getenv("ARC_DSD_POLICY_TIMED") || atoi(getenv("ARC_DSD_POLICY_TIMED")) != 0;
    dsd_policy_margin_ = getenv("ARC_DSD_POLICY_MARGIN") ? atof(getenv("ARC_DSD_POLICY_MARGIN")) : 0.05;
    dsd_policy_reset();
    if (dsd_gpu_head_) dsd_conf_g_ = buf(dsd_conf_h_.size() * 4, dsd_conf_h_.data());
    {
      const GgufTensor& w1 = d.get("markov_w1.weight");
      if (w1.type != GGML_BF16 || w1.dims.size() < 2 || w1.dims[0] != (uint64_t)dsd_R_ ||
          w1.dims[1] != (uint64_t)hp.n_vocab || w1.nbytes != w1.nelements() * 2)
        throw std::runtime_error("DSpark: unexpected tensor shape/type: markov_w1.weight");
      dsd_w1_ = &w1;
      dsd_w1_rb_ = (size_t)(w1.nbytes / w1.dims[1]);
      if (dsd_gpu_head_) dsd_w1_g_ = buf(w1.nbytes, w1.data);
    }
    {
      const GgufTensor& w2 = d.get("markov_w2.weight");
      if (w2.type != GGML_BF16 || w2.dims.size() < 2 || w2.dims[0] != (uint64_t)dsd_R_ ||
          w2.dims[1] != (uint64_t)hp.n_vocab || w2.nbytes != w2.nelements() * 2)
        throw std::runtime_error("DSpark: unexpected tensor shape/type: markov_w2.weight");
      const int nloc = hp.n_vocab;  // (owner runs the drafter's head on the full vocabulary)
      const size_t rb2 = (size_t)(w2.nbytes / w2.dims[1]);
      if (nloc <= 0 || rb2 != (size_t)dsd_R_ * 2)
        throw std::runtime_error("DSpark: markov_w2 does not match the output head's vocabulary rows");
      dsd_w2_ = buf(w2.nbytes, w2.data);
      dsd_nloc_ = nloc;
    }

    const int F = dF, Fs = F * dSh, HC = 4, MIX = (2 + HC) * HC, GK = H / dG * D;
    // Kept routed experts, as Basalt's DeepSeek-V4.1 DSpark: a stage loads its selected experts in ascending order and
    // runs the router over just those rows (the full router with the others' bias at -infinity is equivalent). A
    // Basalt expert profile (ARC_DSD_RANKING) gives the rank; without one, the router bias orders the experts so the
    // kept set is not simply the lowest index range.
    dsd_keep_ = std::min(32, dNE);
    if (const char* ks = getenv("ARC_DSD_KEEP")) {
      const int v = atoi(ks);
      if (v > 0) dsd_keep_ = std::clamp(v, 1, std::min(128, dNE));
    }
    struct DsdRank {
      std::vector<std::pair<int, int>> pairs;
      bool ok = false;
    } rank;
    if (const char* rp = getenv("ARC_DSD_RANKING"); rp && *rp) {
      std::ifstream rf(rp, std::ios::binary);
      uint32_t hdr[5] = {};
      if (rf.read((char*)hdr, sizeof hdr) && hdr[1] == (uint32_t)nl && hdr[2] == (uint32_t)dNE &&
          hdr[4] <= hdr[3] && hdr[4] <= (uint32_t)(nl * dNE)) {
        std::vector<uint16_t> raw((size_t)hdr[4] * 2);
        if (raw.empty() || rf.read((char*)raw.data(), (std::streamsize)(raw.size() * 2))) {
          bool good = true;
          std::vector<uint8_t> seen((size_t)nl * dNE, 0);
          for (uint32_t i = 0; i < hdr[4]; ++i) {
            const int l = raw[(size_t)i * 2], e = raw[(size_t)i * 2 + 1];
            if (l < 0 || l >= nl || e < 0 || e >= dNE || seen[(size_t)l * dNE + e]) {
              good = false;
              break;
            }
            seen[(size_t)l * dNE + e] = 1;
            rank.pairs.emplace_back(l, e);
          }
          rank.ok = good;
        }
      }
      if (!rank.ok) LOG_WRN("DSpark: ARC_DSD_RANKING=%s is not a %dx%d expert profile; ordering by router bias\n", rp, nl, dNE);
    }
    std::vector<std::vector<int>> kept((size_t)nl);
    for (int il = 0; il < nl; ++il) {
      std::vector<uint8_t> used((size_t)dNE, 0);
      if (rank.ok) {
        for (const auto& [l, e] : rank.pairs)
          if (l == il && !used[e] && (int)kept[il].size() < dsd_keep_) {
            used[e] = 1;
            kept[il].push_back(e);
          }
      }
      if ((int)kept[il].size() < dsd_keep_) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const GgufTensor& b = d.get(p + "exp_probs_b.bias");
        if (b.nelements() != (uint64_t)dNE) throw std::runtime_error("DSpark: unexpected tensor shape: " + b.name);
        std::vector<float> bv((size_t)dNE);
        dequant_row(b.type, b.data, dNE, bv.data());
        std::vector<int> order((size_t)dNE);
        for (int e = 0; e < dNE; ++e) order[(size_t)e] = e;
        std::stable_sort(order.begin(), order.end(), [&](int a, int c) {
          return bv[(size_t)a] != bv[(size_t)c] ? bv[(size_t)a] > bv[(size_t)c] : a < c;
        });
        for (int e : order)
          if (!used[e] && (int)kept[il].size() < dsd_keep_) {
            used[e] = 1;
            kept[il].push_back(e);
          }
      }
      std::sort(kept[il].begin(), kept[il].end());
    }
    const size_t dsd_g0 = gpu_bytes;
    dsd_l_.clear();
    dsd_l_.resize(nl);
    for (int il = 0; il < nl; ++il) {
      DsdLayer& L = dsd_l_[il];
      const std::string p = "blk." + std::to_string(il) + ".";
      const std::vector<int>& kp = kept[(size_t)il];
      L.q_a = load_w(p + "attn_q_a.weight", dQL, E);
      L.q_a_norm = load_vec(p + "attn_q_a_norm.weight", dQL);
      L.q_b = load_w(p + "attn_q_b.weight", H * D, dQL);
      L.kv = load_w(p + "attn_kv.weight", D, E);
      L.kv_norm = load_vec(p + "attn_kv_a_norm.weight", D);
      L.sinks = load_vec(p + "attn_sinks.weight", H);
      L.attn_norm = load_vec(p + "attn_norm.weight", E);
      L.ffn_norm = load_vec(p + "ffn_norm.weight", E);
      {
        const GgufTensor& b = d.get(p + "exp_probs_b.bias");
        if (b.nelements() != (uint64_t)dNE) throw std::runtime_error("DSpark: unexpected tensor shape: " + b.name);
        std::vector<float> full((size_t)dNE), bv((size_t)kp.size());
        dequant_row(b.type, b.data, dNE, full.data());
        for (size_t i = 0; i < kp.size(); ++i) bv[i] = full[(size_t)kp[i]];
        L.ebias = buf(bv.size() * 4, bv.data());
      }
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
      const int NR = ((int)kp.size() + 1 + 15) / 16 * 16;
      {
        const GgufTensor& r = d.get(p + "ffn_gate_inp.weight");
        if (r.dims.size() < 2 || (int)r.dims[0] != E || (int)r.dims[1] != dNE || r.nbytes % (size_t)dNE)
          throw std::runtime_error("DSpark: unexpected tensor shape: " + r.name);
        const size_t rb = (size_t)(r.nbytes / (size_t)dNE);
        std::vector<float> rv((size_t)NR * E, 0.0f);
        for (size_t i = 0; i < kp.size(); ++i)
          dequant_row(r.type, r.data + (size_t)kp[i] * rb, E, &rv[i * E]);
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
        if (t.nbytes % dNE) throw std::runtime_error("DSpark: unexpected expert tensor bytes: " + t.name);
        const size_t one = (size_t)(t.nbytes / dNE);
        M.ex_type[i] = t.type;
        if (kp.size() == (size_t)dNE) {
          M.ex_q[i] = upload_padded(t.type, t.data, t.nbytes);
        } else if (opt.dry) {
          M.ex_q[i] = upload_padded(t.type, nullptr, one * kp.size());
        } else {
          std::vector<uint8_t> sub(one * kp.size());
          for (size_t j = 0; j < kp.size(); ++j)
            memcpy(sub.data() + j * one, t.data + (size_t)kp[j] * one, one);
          M.ex_q[i] = upload_padded(t.type, sub.data(), sub.size());
        }
      }
      clFinish(cl_.queue);
    }
    dsd_weight_bytes_ = gpu_bytes - dsd_g0;
    has_mtp = true;
    dsd_ = true;
    clFinish(cl_.queue);
    const bool ranked = rank.ok;
    zlog::eprintf("inferzero: DeepSeek-V4.1 DSpark drafter %s: %d layers, taps %d,%d,%d, %d drafts, window %d, %d "
                  "vocabulary rows (owner GPU %d), %d of %d experts a stage (%s), %.2f GiB weights, %s head, %s policy\n",
                  path.c_str(), nl, dsd_tl_[0], nt > 1 ? dsd_tl_[1] : -1, nt > 2 ? dsd_tl_[2] : -1, dsd_B_, dsd_W_,
                  dsd_nloc_, opt.tp_rank, (int)kept[0].size(), dNE, ranked ? "profile" : "bias order",
                  dsd_weight_bytes_ / 1073741824.0, dsd_gpu_head_ ? "GPU" : "host",
                  dsd_policy_on_ ? (dsd_policy_timed_ ? "adaptive" : "adaptive-untimed") : "fixed");
  }
