// STQ-Trellis PAIR1 routed experts of a .basalt pack (DeepSeek-V4.1-Flash STQ): a part of class Engine (zero/engine.h),
// included inside the class body before engine_moe.h.  The dense weights, router, shared expert and Engram are the
// pack's GGUF views (src/gguf.h parses the .basalt meta into GgufFile, src/basalt.h reads the expert blobs).  Routing is
// the engine's own moe_route / moe_scan / moe_scatter; every selected expert's blob is read from the pack's `experts`
// section, uploaded once per expert for the chunk, and its gate / up / clamped SwiGLU / down run on zero/kernels/
// stq_pair.cl (the same formulas as src/stq_pair.h).  The weighted rows go into my_ (slot rows), and the engine's
// swiglu_quant + shared-expert down + moe_combine finish the layer as for any DeepSeek-V4.1 MoE layer.  Under a
// tensor split, each shard runs the selected experts in its own range (the same tp_moe_tiles1 / tp_moe_mask /
// tp_moe_scatter path as the other MoE models; every shard can read any blob from the pack), and the combine becomes
// tp_moe_combine's sum.

  BasaltFile basalt_;
  std::vector<uint8_t> stq_host_;
  size_t stq_blob_cap_ = 0;
  uint8_t* stq_pin_ = nullptr;  // (stq_batch_ pinned host slots, each stq_blob_cap_ bytes; in host_ptrs_)
  int stq_batch_ = 8, stq_split_ = 4;  // (ARC_BASALT_BATCH / ARC_BASALT_SPLIT: read tuning, see basalt_stq_alloc)
  size_t stq_blob_stride_ = 0;  // (aligned bytes per expert slot in the GPU batch buffer)
  cl_mem stq_blob_ = nullptr, stq_xg_ = nullptr, stq_xu_ = nullptr, stq_zg_ = nullptr, stq_zu_ = nullptr,
         stq_g_ = nullptr, stq_u_ = nullptr, stq_h_ = nullptr, stq_xd_ = nullptr, stq_zd_ = nullptr, stq_y_ = nullptr;
  // (prompt tiles: one expert's trellis decoded once for up to stq_tb_ token rows, ARC_STQ_BATCH=0 turns it off,
  //  ARC_STQ_TB=N sets the tile (multiple of 4, 4..32, default 16); descriptors hold [token, my_ slot, weight bits, 0])
  int stq_tb_ = 16, stq_bands_ = 4;  // (ARC_STQ_BANDS: band pairs per work-group, 4 = default, 1 = original 32 work-items)
  bool stq_batch_kernels_ = true, stq_grf_ = false, stq_db_gemv_ = false, stq_db_gemm_ = true;
  std::string stq_defs_, stq_gemv_defs_;
  cl_mem stq_bxg_ = nullptr, stq_bxu_ = nullptr, stq_bzg_ = nullptr, stq_bzu_ = nullptr, stq_bg_ = nullptr,
         stq_bu_ = nullptr, stq_bh_ = nullptr, stq_bxd_ = nullptr, stq_bzd_ = nullptr, stq_by_ = nullptr;
  cl_mem stq_jobs_ = nullptr;
  std::vector<uint32_t> stq_jobs_h_;
  struct StqPair {
    int expert, token, slot;
    float weight;
  };
  // (WP4 / 4-GPU VRAM: optional LRU cache of selected routed experts on this GPU, each in one stq_blob_stride_ slot)
  std::vector<cl_mem> basalt_cache_chunks_;  // (each under 2 GiB: the STQ kernel offsets are 32-bit)
  int basalt_cache_slots_ = 0, basalt_cache_next_ = 0, basalt_cache_chunk_slots_ = 0;
  size_t basalt_cache_stride_ = 0;
  std::vector<int> basalt_cache_slot_, basalt_cache_key_;  // ([layer*n_expert] -> slot, [slot] -> key)
  std::vector<uint64_t> basalt_cache_use_;
  std::vector<int> basalt_cache_pending_;  // (slots read by compute commands queued since the last sync)
  uint64_t basalt_cache_clock_ = 0, basalt_cache_hits_ = 0, basalt_cache_misses_ = 0;
  bool basalt_upload_overlap_ = true;  // (ARC_BASALT_UPLOAD_OVERLAP=0: copies after the queue drain, as before)
  int basalt_upload_ev_ = 0;           // (next tp_event index for overlapped expert uploads)
  void basalt_stq_alloc() {
    if (!hp.basalt || opt.dry || stq_blob_) return;
    // (On a tensor split each shard has one to a few experts a layer: a batch of 1 lets the CPU preload the next
    //  expert while the GPU runs the current one.  One GPU keeps batches of 8: its prompt chunks have many experts.)
    if (const char* e = getenv("ARC_BASALT_BATCH")) stq_batch_ = std::clamp(atoi(e), 1, 32);
    else if (tp_on()) stq_batch_ = 1;
    if (const char* e = getenv("ARC_BASALT_SPLIT")) stq_split_ = std::clamp(atoi(e), 1, 16);
    if (const char* e = getenv("ARC_STQ_BATCH")) stq_batch_kernels_ = atoi(e) != 0;
    if (const char* e = getenv("ARC_STQ_TB")) {
      stq_tb_ = std::clamp(atoi(e), 1, 32);
      if (stq_tb_ % 4) stq_tb_ = std::min(32, (stq_tb_ + 3) / 4 * 4);
    }
    if (const char* e = getenv("ARC_STQ_GRF")) stq_grf_ = atoi(e) != 0;
    if (const char* e = getenv("ARC_STQ_DB")) stq_db_gemv_ = stq_db_gemm_ = atoi(e) != 0;
    if (const char* e = getenv("ARC_STQ_DB_GEMV")) stq_db_gemv_ = atoi(e) != 0;
    if (const char* e = getenv("ARC_STQ_DB_GEMM")) stq_db_gemm_ = atoi(e) != 0;
    if (const char* e = getenv("ARC_STQ_BANDS")) stq_bands_ = std::clamp(atoi(e), 1, 8);
    if (const char* e = getenv("ARC_BASALT_UPLOAD_OVERLAP")) basalt_upload_overlap_ = atoi(e) != 0;
    const std::string bands_def = "-DSTQ_BANDS=" + std::to_string(stq_bands_);
    stq_gemv_defs_ = bands_def + " -DSTQ_DB=" + std::to_string(stq_db_gemv_ ? 1 : 0);
    stq_defs_ = "-DSTQ_TB=" + std::to_string(stq_tb_) + " " + bands_def + " -DSTQ_DB=" +
                std::to_string(stq_db_gemm_ ? 1 : 0) + (stq_grf_ ? " -cl-intel-256-GRF-per-thread" : "");
    uint64_t max_blob = 0;
    for (const BasaltLayerLayout& l : basalt_.layers)
      if (l.slot_bytes > max_blob) max_blob = l.slot_bytes;
    const int E = hp.n_embd, F = hp.n_ff_exp;
    stq_blob_cap_ = (size_t)max_blob;
    stq_blob_stride_ = (stq_blob_cap_ + 63) / 64 * 64;
    stq_blob_ = buf(stq_blob_stride_ * (size_t)stq_batch_);  // (a batch's expert slots on the GPU)
    stq_pin_ = (uint8_t*)zrt::host_alloc((size_t)stq_batch_ * stq_blob_cap_);
    host_ptrs_.push_back(stq_pin_);
    stq_xg_ = buf((size_t)E * 4);
    stq_xu_ = buf((size_t)E * 4);
    stq_zg_ = buf((size_t)F * 4);
    stq_zu_ = buf((size_t)F * 4);
    stq_g_ = buf((size_t)F * 4);
    stq_u_ = buf((size_t)F * 4);
    stq_h_ = buf((size_t)F * 4);
    stq_xd_ = buf((size_t)F * 4);
    stq_zd_ = buf((size_t)E * 4);
    stq_y_ = buf((size_t)E * 4);
    if (stq_batch_kernels_) {
      const size_t tb = (size_t)stq_tb_;
      stq_bxg_ = buf(tb * E * 4);
      stq_bxu_ = buf(tb * E * 4);
      stq_bzg_ = buf(tb * F * 4);
      stq_bzu_ = buf(tb * F * 4);
      stq_bg_ = buf(tb * F * 4);
      stq_bu_ = buf(tb * F * 4);
      stq_bh_ = buf(tb * F * 4);
      stq_bxd_ = buf(tb * F * 4);
      stq_bzd_ = buf(tb * E * 4);
      stq_by_ = buf(tb * E * 4);
      stq_jobs_ = buf((size_t)max_chunk * hp.n_expert_used * 16);
      stq_jobs_h_.reserve((size_t)max_chunk * hp.n_expert_used * 4);
    }
  }

  // Allocate the .basalt routed-expert cache in the free VRAM left after the model, context and buffers. On a tensor
  // split every shard has its own cache on its own GPU, so the caches together use all four cards' spare memory.
  // ARC_BASALT_CACHE_GB=N sets each shard's cache size; =auto uses the spare room after the model. Unset: off
  // (opt-in; the hit path was verified bit for bit against the uncached run).
  void basalt_cache_alloc() {
    if (!hp.basalt || opt.dry || !stq_blob_stride_ || !basalt_cache_chunks_.empty()) return;
    const double GiB = 1073741824.0;
    size_t bytes = 0;
    const char* env = getenv("ARC_BASALT_CACHE_GB");
    if (!env) return;
    if (std::string(env) == "auto") {
      const double mine = (double)plan_dev_->device_bytes.load() - dev_bytes0_;
      const double used = std::max((double)gpu_bytes, mine);
      const double room = (double)device_mem() - driver_slack() - used - 0.5 * GiB -
                          (double)snapshot_bytes() * std::max(opt.slots, 1) - (double)opt.reserve_here();
      bytes = room > 0 ? (size_t)room : 0;
    } else {
      const double gb = atof(env);
      bytes = gb > 0 ? (size_t)(gb * GiB) : 0;
    }
    int slots = (int)(bytes / stq_blob_stride_);
    const int all = (int)(basalt_.n_layer * basalt_.n_expert);
    slots = std::min(slots, all);
    if (slots <= 0) return;
    basalt_cache_stride_ = stq_blob_stride_;
    basalt_cache_chunk_slots_ =
        (int)std::max<size_t>(1, ((size_t)2 << 30) / basalt_cache_stride_);
    for (int s0 = 0; s0 < slots; s0 += basalt_cache_chunk_slots_) {
      const int n = std::min(basalt_cache_chunk_slots_, slots - s0);
      basalt_cache_chunks_.push_back(buf((size_t)n * basalt_cache_stride_));
    }
    basalt_cache_slots_ = slots;
    basalt_cache_next_ = 0;
    basalt_cache_slot_.assign((size_t)all, -1);
    basalt_cache_key_.assign((size_t)slots, -1);
    basalt_cache_use_.assign((size_t)slots, 0);
    zlog::eprintf("inferzero: .basalt expert cache on GPU %d: %.2f GiB, %d slots of %.1f MiB in %zu chunks%s\n",
                  opt.tp_rank, (double)slots * basalt_cache_stride_ / GiB, slots, basalt_cache_stride_ / 1048576.0,
                  basalt_cache_chunks_.size(), tp_on() ? " (one cache a shard: all cards' spare VRAM)" : "");
  }
  int basalt_cache_key(int layer, int expert) const { return layer * (int)basalt_.n_expert + expert; }
  cl_mem basalt_cache_mem(int slot) const {
    return basalt_cache_chunks_[(size_t)(slot / basalt_cache_chunk_slots_)];
  }
  size_t basalt_cache_off(int slot) const {
    return (size_t)(slot % basalt_cache_chunk_slots_) * basalt_cache_stride_;
  }
  int basalt_cache_find(int layer, int expert) {
    if (basalt_cache_slots_ <= 0) return -1;
    const int key = basalt_cache_key(layer, expert);
    const int s = basalt_cache_slot_[(size_t)key];
    if (s >= 0) {
      basalt_cache_use_[(size_t)s] = ++basalt_cache_clock_;
      ++basalt_cache_hits_;
    }
    return s;
  }
  int basalt_cache_put(int layer, int expert) {
    const int key = basalt_cache_key(layer, expert);
    int s;
    if (basalt_cache_next_ < basalt_cache_slots_) {
      s = basalt_cache_next_++;
    } else {
      s = 0;
      uint64_t oldest = basalt_cache_use_[0];
      for (int i = 1; i < basalt_cache_slots_; ++i)
        if (basalt_cache_use_[(size_t)i] < oldest) oldest = basalt_cache_use_[(size_t)i], s = i;
    }
    const int old = basalt_cache_key_[(size_t)s];
    if (old >= 0) basalt_cache_slot_[(size_t)old] = -1;
    basalt_cache_key_[(size_t)s] = key;
    basalt_cache_slot_[(size_t)key] = s;
    basalt_cache_use_[(size_t)s] = ++basalt_cache_clock_;
    ++basalt_cache_misses_;
    return s;
  }
 public:
  std::string basalt_cache_stats() const {
    if (basalt_cache_slots_ <= 0) return "";
    char b[200];
    const uint64_t n = basalt_cache_hits_ + basalt_cache_misses_;
    snprintf(b, sizeof b, ".basalt expert cache: %llu hits / %llu misses (%.1f %% hit), %d slots of %.1f MiB",
             (unsigned long long)basalt_cache_hits_, (unsigned long long)basalt_cache_misses_,
             n ? 100.0 * (double)basalt_cache_hits_ / (double)n : 0.0, basalt_cache_slots_,
             basalt_cache_stride_ / 1048576.0);
    return b;
  }
 private:

  // One (token, expert) pair on the expert blob already uploaded to stq_blob_ at offset 0.  `x_off` is the token row's
  // float offset in hco_ (token * E); the weighted output is written to my_[out_slot * E .. +E).
  void basalt_stq_expert_run(const BasaltExpertLayout& be, const stq::ExpertRef& f, int x_off, int out_slot,
                             float weight, size_t blob_off, cl_mem blob) {
    const int E = hp.n_embd, F = hp.n_ff_exp;
    cl_kernel kr = kernel("stq", "", "stq_rot128");
    cl_kernel kg = kernel("stq", stq_gemv_defs_, "stq_pair_gemv");
    cl_kernel ks = kernel("stq", "", "stq_swiglu");
    cl_kernel ka = kernel("stq", "", "stq_axpy");
    const int blob_half = (int)(blob_off / 2);
    auto rot = [&](cl_mem in, int xoff, int soff, int len, int mode, cl_mem out) {
      set_args(kr, 0, in, blob, xoff, soff + blob_half, len, mode, out);
      size_t gws = (size_t)len, lws = 128;
      run("stq_rot128", kr, 1, &gws, &lws);
    };
    auto gemv = [&](size_t woff_bytes, int type, int nin, int nout, cl_mem xr, cl_mem z) {
      const int n = stq::pair_n(type);
      const stq::PairRow& pr = stq::pair_row(n);
      const cl_uint cw_mask = stq::pair_window(type) == 18 ? 0x3ffffu : 0xffffu;
      set_args(kg, 0, blob, (int)((blob_off + woff_bytes) / 4), n, nin, nout, (cl_uint)pr.mult, (cl_uint)pr.rot,
               (cl_uint)pr.mask0, (cl_uint)pr.mask1, cw_mask, xr, z);
      const int bands = stq_bands_, nb = nout / 32;
      size_t lws = (size_t)32 * bands, gws = (size_t)((nb + bands - 1) / bands) * lws;
      run("stq_pair_gemv", kg, 1, &gws, &lws);
    };
    const int vec_half = (int)(f.vec_off / 2);
    rot(hco_, x_off, vec_half + f.suh_g, E, 0, stq_xg_);
    gemv(f.gate_off, be.gu_type, E, F, stq_xg_, stq_zg_);
    rot(stq_zg_, 0, vec_half + f.svh_g, F, 1, stq_g_);
    rot(hco_, x_off, vec_half + f.suh_u, E, 0, stq_xu_);
    gemv(f.up_off, be.up_type, E, F, stq_xu_, stq_zu_);
    rot(stq_zu_, 0, vec_half + f.svh_u, F, 1, stq_u_);
    {
      set_args(ks, 0, stq_g_, stq_u_, F, ds_.clamp, stq_h_);
      size_t lws = 256, gws = (size_t)((F + 255) / 256 * 256);
      run("stq_swiglu", ks, 1, &gws, &lws);
    }
    rot(stq_h_, 0, vec_half + f.suh_d, F, 0, stq_xd_);
    gemv(f.down_off, be.d_type, F, E, stq_xd_, stq_zd_);
    rot(stq_zd_, 0, vec_half + f.svh_d, E, 1, stq_y_);
    {
      set_args(ka, 0, my_, stq_y_, out_slot * E, E, weight, 0);
      size_t lws = 256, gws = (size_t)((E + 255) / 256 * 256);
      run("stq_axpy", ka, 1, &gws, &lws);
    }
  }

  // The same expert forward for a group of pairs that share the blob already on the GPU (prompt tiles): up to
  // stq_tb_ token rows at a time, the trellis decoded once per kt and applied to each row (stq_pair_gemm), with the
  // same rotations / SwiGLU / weighted rows as basalt_stq_expert_run (bit for bit per row).
  void basalt_stq_group_batch(const BasaltExpertLayout& be, const stq::ExpertRef& f, size_t ib, size_t ie,
                              size_t blob_off, cl_mem blob) {
    const int E = hp.n_embd, F = hp.n_ff_exp, TB = stq_tb_;
    cl_kernel kr = kernel("stq", stq_defs_, "stq_rot128_rows");
    cl_kernel kg = kernel("stq", stq_defs_, "stq_pair_gemm");
    cl_kernel ks = kernel("stq", stq_defs_, "stq_swiglu");
    cl_kernel ka = kernel("stq", stq_defs_, "stq_axpy_jobs");
    const int blob_half = (int)(blob_off / 2);
    const int vec_half = (int)(f.vec_off / 2);
    auto rot = [&](cl_mem in, int stride, int gather, cl_mem out, int len, int mode, int soff, size_t jq0,
                   int cnt) {
      set_args(kr, 0, in, blob, soff + blob_half, len, mode, out, stride, stride, gather, stq_jobs_, (int)jq0, cnt);
      size_t gws[2] = {(size_t)len, (size_t)cnt}, lws[2] = {128, 1};
      run("stq_rot128_rows", kr, 2, gws, lws);
    };
    auto gemv = [&](size_t woff_bytes, int type, int nin, int nout, cl_mem xr, cl_mem z, int cnt) {
      const int n = stq::pair_n(type);
      const stq::PairRow& pr = stq::pair_row(n);
      const cl_uint cw_mask = stq::pair_window(type) == 18 ? 0x3ffffu : 0xffffu;
      set_args(kg, 0, blob, (int)((blob_off + woff_bytes) / 4), n, nin, nout, (cl_uint)pr.mult, (cl_uint)pr.rot,
               (cl_uint)pr.mask0, (cl_uint)pr.mask1, cw_mask, xr, z, cnt);
      const int bands = stq_bands_, nb = nout / 32;
      size_t lws = (size_t)32 * bands, gws = (size_t)((nb + bands - 1) / bands) * lws;
      run("stq_pair_gemm", kg, 1, &gws, &lws);
    };
    for (size_t q0 = ib; q0 < ie; q0 += (size_t)TB) {
      const int cnt = (int)std::min<size_t>((size_t)TB, ie - q0);
      rot(hco_, E, 1, stq_bxg_, E, 0, vec_half + f.suh_g, q0, cnt);
      gemv(f.gate_off, be.gu_type, E, F, stq_bxg_, stq_bzg_, cnt);
      rot(stq_bzg_, F, 0, stq_bg_, F, 1, vec_half + f.svh_g, 0, cnt);
      rot(hco_, E, 1, stq_bxu_, E, 0, vec_half + f.suh_u, q0, cnt);
      gemv(f.up_off, be.up_type, E, F, stq_bxu_, stq_bzu_, cnt);
      rot(stq_bzu_, F, 0, stq_bu_, F, 1, vec_half + f.svh_u, 0, cnt);
      set_args(ks, 0, stq_bg_, stq_bu_, cnt * F, ds_.clamp, stq_bh_);
      {
        size_t lws = 256, gws = (size_t)((cnt * F + 255) / 256 * 256);
        run("stq_swiglu", ks, 1, &gws, &lws);
      }
      rot(stq_bh_, F, 0, stq_bxd_, F, 0, vec_half + f.suh_d, 0, cnt);
      gemv(f.down_off, be.d_type, F, E, stq_bxd_, stq_bzd_, cnt);
      rot(stq_bzd_, E, 0, stq_by_, E, 1, vec_half + f.svh_d, 0, cnt);
      set_args(ka, 0, my_, stq_by_, stq_jobs_, (int)q0, E);
      size_t gws[2] = {(size_t)((E + 255) / 256 * 256), (size_t)cnt}, lws[2] = {256, 1};
      run("stq_axpy_jobs", ka, 2, gws, lws);
    }
  }

  // The whole MoE layer of a .basalt DeepSeek-V4.1 pack: routing (the engine's moe_route1 or moe_route + moe_scan +
  // moe_scatter), the STQ routed experts, the shared expert (its gate / up are already in `gu`), and the combine into
  // hco_ (the FFN block output; the caller's ds_expand adds it to the streams).
  void basalt_layer_moe(Layer& L, int T, int Mp, cl_mem rl, cl_mem gu) {
    const int E = hp.n_embd, F = hp.n_ff_exp, Fs = hp.n_ff_shexp, NR = hp.router_rows(), NU = hp.n_expert_used;
    const std::string defs = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) +
                             " -DNU=" + std::to_string(NU) + " -DTM=16 -DROUTE_DS -DRSCALE=" + flt_def(ds_.wscale);
    const auto t_layer = std::chrono::steady_clock::now();
    std::vector<StqPair> jobs;
    std::vector<int> inv_host;  // (multi-GPU ordered combine: choice index -> slot in my_, or -1)
    // Multi-GPU routed experts: ARC_BASALT_DYN=1 assigns this layer's selected expert groups dynamically to the
    // least loaded rank, as basalt does: group cost c = blob_bytes + alpha * pairs, greedy to the lightest rank.
    // Every shard has the same routing and the same blob sizes, so all compute the same assignment; the ordered
    // combine (tp_moe_combine_exact) uses only inv_host, so the result keeps the one-GPU sum order.  Opt-in and off
    // by default: without cache awareness it moves experts away from the shard that cached them (measured slower
    // with ARC_BASALT_CACHE_GB=auto; faster on a short uncached prompt, docs/before-after.md).  ARC_TP_SH_SPLIT=1
    // always keeps the static expert ranges (its tp_moe_combine reads minv_).
    const char* dyn_e = getenv("ARC_BASALT_DYN");
    const bool dyn = tp_moe() && !tp_sh_split_ && opt.tp_size > 1 && dyn_e && atoi(dyn_e) != 0;
    struct AllPair {
      int expert, token, choice;
      float weight;
    };
    auto assign_dynamic = [&](std::vector<AllPair>& all, int nchoices) {
      std::sort(all.begin(), all.end(), [](const AllPair& a, const AllPair& b) { return a.expert < b.expert; });
      inv_host.assign((size_t)nchoices, -1);
      std::vector<double> load((size_t)opt.tp_size, 0.0);
      const char* ae = getenv("ARC_BASALT_DYN_ALPHA");
      const double alpha = ae ? atof(ae) : 2000000.0;
      int slot = 0;
      for (size_t i = 0; i < all.size();) {
        size_t j = i + 1;
        while (j < all.size() && all[j].expert == all[i].expert) ++j;
        const double cost =
            (double)basalt_.expert(L.il, all[i].expert).bytes + alpha * (double)(j - i);
        int best = 0;
        for (int r = 1; r < opt.tp_size; ++r)
          if (load[(size_t)r] < load[(size_t)best]) best = r;
        load[(size_t)best] += cost;
        if (best == opt.tp_rank) {
          for (size_t q = i; q < j; ++q) {
            jobs.push_back(StqPair{all[q].expert, all[q].token, slot, all[q].weight});
            inv_host[(size_t)all[q].choice] = slot;
            ++slot;
          }
        }
        i = j;
      }
    };
    const auto t_route = std::chrono::steady_clock::now();
    if (T == 1) {
      cl_kernel k = kernel("moe", defs, "moe_route1");
      set_args(k, 0, rl, sgate_, mtiles_, stok_, swt_, minv_);
      if (hp.ds41) set_args(k, 6, ds_ebias(L));
      size_t g1 = 16, l1 = 16;
      run("moe_route", k, 1, &g1, &l1);
      if (tp_moe() && !dyn) tp_moe_tiles1();  // (static multi-GPU: this shard's expert tiles only; inv[s] = -1)
      std::vector<int> tl(1 + 3 * (size_t)NU);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
      std::vector<float> wt((size_t)NU);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, swt_, CL_TRUE, 0, wt.size() * 4, wt.data(), 0, nullptr, nullptr));
      const int nt = std::min(tl[0], NU);
      if (dyn) {
        std::vector<AllPair> all;
        all.reserve((size_t)nt);
        for (int kk = 0; kk < nt; ++kk) {
          const int slot = tl[2 + 3 * kk];
          all.push_back(AllPair{tl[1 + 3 * kk], 0, slot, wt[(size_t)slot]});
        }
        assign_dynamic(all, NU);
      } else {
        if (tp_moe()) {
          inv_host.resize((size_t)NU);
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, minv_, CL_TRUE, 0, inv_host.size() * 4, inv_host.data(), 0, nullptr,
                                        nullptr));
        }
        for (int kk = 0; kk < nt; ++kk) {
          const int slot = tl[2 + 3 * kk];
          jobs.push_back(StqPair{tl[1 + 3 * kk], 0, slot, wt[(size_t)slot]});
        }
      }
    } else {
      const int n = T * NU;
      cl_kernel k = kernel("moe", defs, "moe_route");
      set_args(k, 0, rl, NR, T, mids_, mwts_, sgate_, mcount_);
      if (hp.ds41) set_args(k, 7, ds_ebias(L));
      size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
      run("moe_route", k, 2, gws, lws);
      if (tp_moe() && !dyn) tp_moe_mask();  // (static multi-GPU: the other shards' experts get no slots)
      cl_kernel kscan = kernel("moe", defs, "moe_scan");
      set_args(kscan, 0, mcount_, moffs_, mcursor_, mtiles_, mtstart_);
      size_t g1 = (size_t)hp.n_expert, l1 = (size_t)hp.n_expert;
      run("moe_scan", kscan, 1, &g1, &l1);
      if (tp_moe()) {
        if (!dyn) tp_moe_scatter(n);  // (static: this shard's (token, expert) pairs, inv[i] = their slot or -1)
      } else {
        cl_kernel ksc = kernel("moe", defs, "moe_scatter");
        set_args(ksc, 0, mids_, mwts_, n, mcursor_, stok_, swt_, minv_);
        size_t g2 = ((size_t)n + 255) / 256 * 256, l2 = 256;
        run("moe_scatter", ksc, 1, &g2, &l2);
      }
      std::vector<int> ids((size_t)n);
      std::vector<float> wts((size_t)n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mwts_, CL_TRUE, 0, wts.size() * 4, wts.data(), 0, nullptr, nullptr));
      if (dyn) {
        std::vector<AllPair> all;
        all.reserve((size_t)n);
        for (int i = 0; i < n; ++i) all.push_back(AllPair{ids[(size_t)i], i / NU, i, wts[(size_t)i]});
        assign_dynamic(all, n);
      } else {
        inv_host.resize((size_t)n);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, minv_, CL_TRUE, 0, inv_host.size() * 4, inv_host.data(), 0, nullptr,
                                      nullptr));
        jobs.reserve((size_t)n);
        for (int i = 0; i < n; ++i)
          if (inv_host[(size_t)i] >= 0)
            jobs.push_back(StqPair{ids[(size_t)i], i / NU, inv_host[(size_t)i], wts[(size_t)i]});
      }
    }
    if (hprof_.active) hprof_.route_ms += HostProf::ms(t_route, std::chrono::steady_clock::now());
    // Group the jobs by expert: one blob read and upload per expert (a prompt chunk's repeated experts read once).
    std::sort(jobs.begin(), jobs.end(),
              [](const StqPair& a, const StqPair& b) { return a.expert < b.expert; });
    struct Group {
      int expert;
      size_t ib, ie;
      const BasaltExpertLayout* be;
      stq::ExpertRef f;
      const uint8_t* mapped_src;  // (null when the experts section is in a later part: read with BasaltFile::read_expert)
    };
    std::vector<Group> groups;
    const bool mapped = basalt_.section("experts").part == 0;
    for (size_t i = 0; i < jobs.size();) {
      size_t j = i + 1;
      while (j < jobs.size() && jobs[j].expert == jobs[i].expert) ++j;
      const BasaltExpertLayout& be = basalt_.expert(L.il, jobs[i].expert);
      if (!stq::pair_supported(be.gu_type) || !stq::pair_supported(be.up_type) || !stq::pair_supported(be.d_type))
        throw std::runtime_error("basalt: layer " + std::to_string(L.il) + " expert " + std::to_string(jobs[i].expert) +
                                 ": unsupported routed expert type");
      const stq::ExpertRef f = stq::expert_ref_layout(E, F, be.gu_type, be.up_type, be.d_type);
      if (be.bytes != f.total)
        throw std::runtime_error("basalt: layer " + std::to_string(L.il) + " expert " + std::to_string(jobs[i].expert) +
                                 ": blob bytes differ from its types");
      const size_t nb = (size_t)be.bytes;
      if (nb > stq_blob_cap_) throw std::runtime_error("basalt: expert blob past the STQ staging buffer");
      const uint8_t* src = nullptr;
      if (mapped) {
        const uint64_t off = basalt_.expert_offset(L.il, jobs[i].expert);
        if (off > f_.mapped_size() || nb > f_.mapped_size() - off)
          throw std::runtime_error("basalt: expert blob past the mapped pack");
        src = f_.mapped_data() + off;
      }
      groups.push_back(Group{jobs[i].expert, i, j, &be, f, src});
      i = j;
    }
    // Prompt tiles: descriptors [token, my_ slot, weight bits, 0] for the batched expert kernels (only when some
    // expert serves more than one token; a generated token's groups are single rows and keep stq_pair_gemv).
    bool any_multi = false;
    if (stq_batch_kernels_)
      for (const Group& gr : groups)
        if (gr.ie - gr.ib > 1) {
          any_multi = true;
          break;
        }
    if (any_multi) {
      stq_jobs_h_.resize(jobs.size() * 4);
      for (size_t i = 0; i < jobs.size(); ++i) {
        stq_jobs_h_[i * 4 + 0] = (uint32_t)jobs[i].token;
        stq_jobs_h_[i * 4 + 1] = (uint32_t)jobs[i].slot;
        const float w = jobs[i].weight;
        uint32_t wb;
        std::memcpy(&wb, &w, sizeof w);
        stq_jobs_h_[i * 4 + 2] = wb;
        stq_jobs_h_[i * 4 + 3] = 0;
      }
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, stq_jobs_, CL_TRUE, 0, stq_jobs_h_.size() * 4, stq_jobs_h_.data(), 0,
                                    nullptr, nullptr));
    }
    auto run_group = [&](const Group& gr, size_t blob_off, cl_mem blob) {
      if (any_multi && gr.ie - gr.ib > 1) {
        basalt_stq_group_batch(*gr.be, gr.f, gr.ib, gr.ie, blob_off, blob);
      } else {
        for (size_t q = gr.ib; q < gr.ie; ++q)
          basalt_stq_expert_run(*gr.be, gr.f, jobs[q].token * E, jobs[q].slot, jobs[q].weight, blob_off, blob);
      }
    };
    // Read the layer's expert blobs into pinned host slots in parallel (the OS overlaps the page faults of several
    // experts instead of faulting them one at a time), then upload a batch from its pinned slots to the GPU batch
    // buffer (no second bounce copy).  The order of the experts' kernels and their results are unchanged.
    // (ARC_BASALT_SPLIT overrides the threads a blob's read is split into; a tensor split now reads one expert a batch,
    //  so the default 4 lets each shard's team fill its share of the CPU without oversubscribing the others.)
    const int split = stq_split_;
    if (basalt_cache_slots_ > 0) {
      // (cached experts: hits run from their LRU slot, misses read and upload into a slot; kernels stay in group order)
      const int batch = std::max(1, std::min(stq_batch_, basalt_cache_slots_));
      basalt_cache_pending_.clear();  // (the routing reads drained the compute queue)
      auto slot_pending = [&](int s) {
        for (int p : basalt_cache_pending_)
          if (p == s) return true;
        return false;
      };
      size_t g = 0;
      while (g < groups.size()) {
        const int hit = basalt_cache_find(L.il, groups[g].expert);
        if (hit >= 0) {
          const Group& gr = groups[g];
          run_group(gr, basalt_cache_off(hit), basalt_cache_mem(hit));
          basalt_cache_pending_.push_back(hit);
          ++g;
          continue;
        }
        std::vector<size_t> mg;
        std::vector<int> ms;
        mg.reserve((size_t)batch);
        ms.reserve((size_t)batch);
        while (g < groups.size() && (int)mg.size() < batch) {
          if (!mg.empty() &&
              basalt_cache_slot_[(size_t)basalt_cache_key(L.il, groups[g].expert)] >= 0)
            break;
          mg.push_back(g);
          ms.push_back(basalt_cache_put(L.il, groups[g].expert));
          ++g;
        }
        const size_t gn = mg.size();
        if (mapped) {
          const auto t_ld = std::chrono::steady_clock::now();
          const int nthr = std::min(64, (int)gn * split);
#pragma omp parallel for schedule(static) num_threads(nthr)
          for (int t = 0; t < (int)gn * split; ++t) {
            const size_t k = (size_t)t / split;
            const size_t part = (size_t)t % split;
            const Group& gr = groups[mg[k]];
            const size_t nb = (size_t)gr.be->bytes;
            const size_t beg = nb * part / split, end = nb * (part + 1) / split;
            if (end > beg)
              std::memcpy(stq_pin_ + k * stq_blob_cap_ + beg, gr.mapped_src + beg, end - beg);
          }
          if (hprof_.active) hprof_.preload_ms += HostProf::ms(t_ld, std::chrono::steady_clock::now());
          const auto t_wr = std::chrono::steady_clock::now();
          bool overlap = basalt_upload_overlap_;
          if (overlap)
            for (int s : ms)
              if (slot_pending(s)) {
                overlap = false;
                break;
              }
          if (overlap) {
            // (the victim slots are not read by queued kernels: let the copy engine upload while the compute queue runs
            //  the earlier hits; the compute list waits on the copy event before these experts' kernels)
            if (basalt_upload_ev_ >= 32) {  // (all event waits of the previous ring drained; old waits are consumed)
              zrt::sync();
              basalt_cache_pending_.clear();
              basalt_upload_ev_ = 0;
            }
            ze_command_list_handle_t cp = zrt::copy_list();
            ze_event_handle_t ev = zrt::tp_event(basalt_upload_ev_++);
            ZE_CHECK(zeEventHostReset(ev));
            for (size_t k = 0; k < gn; ++k) {
              const Group& gr = groups[mg[k]];
              CL_CHECK(clEnqueueWriteBufferPinnedAsyncOn(cp, basalt_cache_mem(ms[k]), basalt_cache_off(ms[k]),
                                                         (size_t)gr.be->bytes, stq_pin_ + k * stq_blob_cap_));
            }
            ZE_CHECK(zeCommandListAppendBarrier(cp, ev, 0, nullptr));
            zrt::event_wait(ev);
            ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &ev));
          } else {
            for (size_t k = 0; k < gn; ++k) {
              const Group& gr = groups[mg[k]];
              CL_CHECK(clEnqueueWriteBufferPinnedAsync(basalt_cache_mem(ms[k]), basalt_cache_off(ms[k]),
                                                       (size_t)gr.be->bytes, stq_pin_ + k * stq_blob_cap_));
            }
            zrt::sync();
            basalt_cache_pending_.clear();
          }
          if (hprof_.active) {
            hprof_.upload_ms += HostProf::ms(t_wr, std::chrono::steady_clock::now());
            hprof_.experts += gn;
            for (size_t k = 0; k < gn; ++k) hprof_.bytes += (size_t)groups[mg[k]].be->bytes;
          }
        } else {
          for (size_t k = 0; k < gn; ++k) {
            const Group& gr = groups[mg[k]];
            const size_t nb = (size_t)gr.be->bytes;
            basalt_.read_expert(L.il, gr.expert, stq_host_);
            const auto t_wr = std::chrono::steady_clock::now();
            CL_CHECK(clEnqueueWriteBuffer(cl_.queue, basalt_cache_mem(ms[k]), CL_TRUE,
                                          basalt_cache_off(ms[k]), nb, stq_host_.data(), 0, nullptr, nullptr));
            if (hprof_.active) {
              hprof_.upload_ms += HostProf::ms(t_wr, std::chrono::steady_clock::now());
              ++hprof_.experts;
              hprof_.bytes += nb;
            }
          }
          basalt_cache_pending_.clear();
        }
        for (size_t k = 0; k < gn; ++k) {
          const Group& gr = groups[mg[k]];
          run_group(gr, basalt_cache_off(ms[k]), basalt_cache_mem(ms[k]));
          basalt_cache_pending_.push_back(ms[k]);
        }
      }
    } else {
      for (size_t g0 = 0; g0 < groups.size(); g0 += (size_t)stq_batch_) {
        const size_t gn = std::min((size_t)stq_batch_, groups.size() - g0);
        if (mapped) {
          const auto t_ld = std::chrono::steady_clock::now();
          const int nthr = std::min(64, (int)gn * split);
#pragma omp parallel for schedule(static) num_threads(nthr)
          for (int t = 0; t < (int)gn * split; ++t) {
            const size_t k = (size_t)t / split;
            const size_t part = (size_t)t % split;
            const Group& g = groups[g0 + k];
            const size_t nb = (size_t)g.be->bytes;
            const size_t beg = nb * part / split, end = nb * (part + 1) / split;
            if (end > beg)
              std::memcpy(stq_pin_ + k * stq_blob_cap_ + beg, g.mapped_src + beg, end - beg);
          }
          if (hprof_.active) hprof_.preload_ms += HostProf::ms(t_ld, std::chrono::steady_clock::now());
        }
        if (mapped) {
          const auto t_wr = std::chrono::steady_clock::now();
          for (size_t k = 0; k < gn; ++k) {
            const Group& g = groups[g0 + k];
            const size_t nb = (size_t)g.be->bytes;
            CL_CHECK(clEnqueueWriteBufferPinnedAsync(stq_blob_, k * stq_blob_stride_, nb,
                                                     stq_pin_ + k * stq_blob_cap_));
          }
          zrt::sync();
          if (hprof_.active) {
            hprof_.upload_ms += HostProf::ms(t_wr, std::chrono::steady_clock::now());
            hprof_.experts += gn;
            for (size_t k = 0; k < gn; ++k) hprof_.bytes += (size_t)groups[g0 + k].be->bytes;
          }
          for (size_t k = 0; k < gn; ++k) {
            const Group& g = groups[g0 + k];
            run_group(g, k * stq_blob_stride_, stq_blob_);
          }
        } else {
          for (size_t k = 0; k < gn; ++k) {
            const Group& g = groups[g0 + k];
            const size_t nb = (size_t)g.be->bytes;
            basalt_.read_expert(L.il, g.expert, stq_host_);
            const auto t_wr = std::chrono::steady_clock::now();
            CL_CHECK(clEnqueueWriteBuffer(cl_.queue, stq_blob_, CL_TRUE, k * stq_blob_stride_, nb, stq_host_.data(), 0,
                                          nullptr, nullptr));
            if (hprof_.active) {
              hprof_.upload_ms += HostProf::ms(t_wr, std::chrono::steady_clock::now());
              ++hprof_.experts;
              hprof_.bytes += nb;
            }
            run_group(g, k * stq_blob_stride_, stq_blob_);
          }
        }
      }
    }
    // The shared expert's down projection: swiglu_quant on its gate / up (gu = big_), then gemm_down_sh into msh_.
    if (Fs > 0) {
      int a32 = 1, gelu = 0;
      set_args(k_swiglu_, 0, gu, Fs, Mp, T, aq_, asc_, absum_, a32, 0, gelu);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("swiglu_quant", k_swiglu_, Fs, T);
      else run("swiglu_quant", k_swiglu_, 2, gws, lws);
      linear("gemm_down_sh", L.down_sh, Mp, msh_, E, 0, 0, true);
    }
    // Combine: hco_ = sum_k my_[inv[k]] + sgate * msh_ (z = 1 reads the block output as zero, as DeepSeek-V4.1's).
    if (tp_moe()) {
      tp_build();  // (the dynamic assignment above skipped tp_moe_mask/scatter/tiles1, which build tp.cl)
      if (!tp_sh_split_)
        tp_moe_combine_exact(T, inv_host.data());  // (choice-order sum, bit for bit the one-GPU combine)
      else
        tp_moe_combine(T);  // (shared columns divided over the GPUs: the shared part is a sum of their parts)
    } else {
      cl_kernel k = kernel("moe", defs, "moe_combine");
      const int z = 1;
      set_args(k, 0, hco_, msh_, sgate_, my_, minv_, E, z);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};
      run("moe_combine", k, 2, gws, lws);
    }
    if (hprof_.active) hprof_.basalt_layer_ms += HostProf::ms(t_layer, std::chrono::steady_clock::now());
  }
