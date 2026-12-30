// STQ-Trellis PAIR1 routed experts of a .basalt pack (DeepSeek-V4.1-Flash STQ): a part of class Engine (zero/engine.h),
// included inside the class body before engine_moe.h.  The dense weights, router, shared expert and Engram are the
// pack's GGUF views (src/gguf.h parses the .basalt meta into GgufFile, src/basalt.h reads the expert blobs).  Routing is
// the engine's own moe_route / moe_scan / moe_scatter; every selected expert's blob is read from the pack's `experts`
// section, uploaded once per expert for the chunk, and its gate / up / clamped SwiGLU / down run on zero/kernels/
// stq_pair.cl (the same formulas as src/stq_pair.h).  The weighted rows go into my_ (slot rows), and the engine's
// swiglu_quant + shared-expert down + moe_combine finish the layer as for any DeepSeek-V4.1 MoE layer.

  BasaltFile basalt_;
  std::vector<uint8_t> stq_host_;
  size_t stq_blob_cap_ = 0;
  uint8_t* stq_pin_ = nullptr;  // (kStqBatch pinned host slots, each stq_blob_cap_ bytes; in host_ptrs_)
  static constexpr int kStqBatch = 8;
  static constexpr int kStqSplit = 4;  // (threads a blob's read is split into: more outstanding NVMe reads)
  cl_mem stq_blob_ = nullptr, stq_xg_ = nullptr, stq_xu_ = nullptr, stq_zg_ = nullptr, stq_zu_ = nullptr,
         stq_g_ = nullptr, stq_u_ = nullptr, stq_h_ = nullptr, stq_xd_ = nullptr, stq_zd_ = nullptr, stq_y_ = nullptr;
  // (ARC_BASALT_PROF=1: host-side expert staging / routing waits and layer wall time, summed over one forward)
  double stq_prof_write_ms_ = 0, stq_prof_preload_ms_ = 0, stq_prof_route_ms_ = 0, stq_prof_layer_ms_ = 0;
  uint64_t stq_prof_experts_ = 0, stq_prof_bytes_ = 0;

  void basalt_stq_alloc() {
    if (!hp.basalt || opt.dry || stq_blob_) return;
    uint64_t max_blob = 0;
    for (const BasaltLayerLayout& l : basalt_.layers)
      if (l.slot_bytes > max_blob) max_blob = l.slot_bytes;
    const int E = hp.n_embd, F = hp.n_ff_exp;
    stq_blob_cap_ = (size_t)max_blob;
    stq_blob_ = buf(stq_blob_cap_);
    stq_pin_ = (uint8_t*)zrt::host_alloc((size_t)kStqBatch * stq_blob_cap_);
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
  }

  // One (token, expert) pair on the expert blob already uploaded to stq_blob_ at offset 0.  `x_off` is the token row's
  // float offset in hco_ (token * E); the weighted output is written to my_[out_slot * E .. +E).
  void basalt_stq_expert_run(const BasaltExpertLayout& be, const stq::ExpertRef& f, int x_off, int out_slot,
                             float weight) {
    const int E = hp.n_embd, F = hp.n_ff_exp;
    cl_kernel kr = kernel("stq", "", "stq_rot128");
    cl_kernel kg = kernel("stq", "", "stq_pair_gemv");
    cl_kernel ks = kernel("stq", "", "stq_swiglu");
    cl_kernel ka = kernel("stq", "", "stq_axpy");
    auto rot = [&](cl_mem in, int xoff, int soff, int len, int mode, cl_mem out) {
      set_args(kr, 0, in, stq_blob_, xoff, soff, len, mode, out);
      size_t gws = (size_t)len, lws = 128;
      run("stq_rot128", kr, 1, &gws, &lws);
    };
    auto gemv = [&](size_t woff_bytes, int type, int nin, int nout, cl_mem xr, cl_mem z) {
      const int n = stq::pair_n(type);
      const stq::PairRow& pr = stq::pair_row(n);
      const cl_uint cw_mask = stq::pair_window(type) == 18 ? 0x3ffffu : 0xffffu;
      set_args(kg, 0, stq_blob_, (int)(woff_bytes / 4), n, nin, nout, (cl_uint)pr.mult, (cl_uint)pr.rot,
               (cl_uint)pr.mask0, (cl_uint)pr.mask1, cw_mask, xr, z);
      size_t lws = 32, gws = (size_t)nout;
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

  // The whole MoE layer of a .basalt DeepSeek-V4.1 pack: routing (the engine's moe_route1 or moe_route + moe_scan +
  // moe_scatter), the STQ routed experts, the shared expert (its gate / up are already in `gu`), and the combine into
  // hco_ (the FFN block output; the caller's ds_expand adds it to the streams).
  void basalt_layer_moe(Layer& L, int T, int Mp, cl_mem rl, cl_mem gu) {
    const int E = hp.n_embd, F = hp.n_ff_exp, Fs = hp.n_ff_shexp, NR = hp.router_rows(), NU = hp.n_expert_used;
    const std::string defs = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) +
                             " -DNU=" + std::to_string(NU) + " -DTM=16 -DROUTE_DS -DRSCALE=" + flt_def(ds_.wscale);
    static const bool bprof = getenv("ARC_BASALT_PROF") && atoi(getenv("ARC_BASALT_PROF")) != 0;
    const auto t_layer = std::chrono::steady_clock::now();
    if (bprof && L.il == 0) {
      stq_prof_write_ms_ = stq_prof_preload_ms_ = stq_prof_route_ms_ = stq_prof_layer_ms_ = 0;
      stq_prof_experts_ = stq_prof_bytes_ = 0;
    }
    struct Job {
      int expert, token, slot;
      float weight;
    };
    std::vector<Job> jobs;
    const auto t_route = std::chrono::steady_clock::now();
    if (T == 1) {
      cl_kernel k = kernel("moe", defs, "moe_route1");
      set_args(k, 0, rl, sgate_, mtiles_, stok_, swt_, minv_);
      if (hp.ds41) set_args(k, 6, ds_ebias(L));
      size_t g1 = 16, l1 = 16;
      run("moe_route", k, 1, &g1, &l1);
      std::vector<int> tl(1 + 3 * (size_t)NU);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
      std::vector<float> wt((size_t)NU);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, swt_, CL_TRUE, 0, wt.size() * 4, wt.data(), 0, nullptr, nullptr));
      const int nt = std::min(tl[0], NU);
      for (int kk = 0; kk < nt; ++kk) jobs.push_back(Job{tl[1 + 3 * kk], 0, tl[2 + 3 * kk], wt[(size_t)kk]});
    } else {
      const int n = T * NU;
      cl_kernel k = kernel("moe", defs, "moe_route");
      set_args(k, 0, rl, NR, T, mids_, mwts_, sgate_, mcount_);
      if (hp.ds41) set_args(k, 7, ds_ebias(L));
      size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
      run("moe_route", k, 2, gws, lws);
      cl_kernel kscan = kernel("moe", defs, "moe_scan");
      set_args(kscan, 0, mcount_, moffs_, mcursor_, mtiles_, mtstart_);
      size_t g1 = (size_t)hp.n_expert, l1 = (size_t)hp.n_expert;
      run("moe_scan", kscan, 1, &g1, &l1);
      cl_kernel ksc = kernel("moe", defs, "moe_scatter");
      set_args(ksc, 0, mids_, mwts_, n, mcursor_, stok_, swt_, minv_);
      size_t g2 = ((size_t)n + 255) / 256 * 256, l2 = 256;
      run("moe_scatter", ksc, 1, &g2, &l2);
      std::vector<int> inv((size_t)n), ids((size_t)n);
      std::vector<float> wts((size_t)n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, minv_, CL_TRUE, 0, inv.size() * 4, inv.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mwts_, CL_TRUE, 0, wts.size() * 4, wts.data(), 0, nullptr, nullptr));
      jobs.reserve((size_t)n);
      for (int i = 0; i < n; ++i) jobs.push_back(Job{ids[(size_t)i], i / NU, inv[(size_t)i], wts[(size_t)i]});
    }
    if (bprof) stq_prof_route_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_route).count();
    // Group the jobs by expert: one blob read and upload per expert (a prompt chunk's repeated experts read once).
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.expert < b.expert; });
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
    // Read the layer's expert blobs into pinned host slots in parallel (the OS overlaps the page faults of several
    // experts instead of faulting them one at a time), then upload each from its own pinned slot to the GPU staging
    // buffer (no second bounce copy).  The order of the experts' kernels and their results are unchanged.
    for (size_t g0 = 0; g0 < groups.size(); g0 += (size_t)kStqBatch) {
      const size_t gn = std::min((size_t)kStqBatch, groups.size() - g0);
      if (mapped) {
        const auto t_ld = std::chrono::steady_clock::now();
        const int nthr = std::min(32, (int)gn * kStqSplit);
#pragma omp parallel for schedule(static) num_threads(nthr)
        for (int t = 0; t < (int)gn * kStqSplit; ++t) {
          const size_t k = (size_t)t / kStqSplit;
          const size_t part = (size_t)t % kStqSplit;
          const Group& g = groups[g0 + k];
          const size_t nb = (size_t)g.be->bytes;
          const size_t beg = nb * part / kStqSplit, end = nb * (part + 1) / kStqSplit;
          if (end > beg)
            std::memcpy(stq_pin_ + k * stq_blob_cap_ + beg, g.mapped_src + beg, end - beg);
        }
        if (bprof) stq_prof_preload_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld).count();
      }
      for (size_t k = 0; k < gn; ++k) {
        const Group& g = groups[g0 + k];
        const size_t nb = (size_t)g.be->bytes;
        const uint8_t* src = nullptr;
        if (mapped) {
          src = stq_pin_ + k * stq_blob_cap_;
        } else {
          basalt_.read_expert(L.il, g.expert, stq_host_);
          src = stq_host_.data();
        }
        const auto t_wr = std::chrono::steady_clock::now();
        if (mapped) CL_CHECK(clEnqueueWriteBufferPinned(stq_blob_, 0, nb, src));
        else CL_CHECK(clEnqueueWriteBuffer(cl_.queue, stq_blob_, CL_TRUE, 0, nb, src, 0, nullptr, nullptr));
        if (bprof) {
          stq_prof_write_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wr).count();
          ++stq_prof_experts_;
          stq_prof_bytes_ += nb;
        }
        for (size_t q = g.ib; q < g.ie; ++q)
          basalt_stq_expert_run(*g.be, g.f, jobs[q].token * E, jobs[q].slot, jobs[q].weight);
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
    {
      cl_kernel k = kernel("moe", defs, "moe_combine");
      const int z = 1;
      set_args(k, 0, hco_, msh_, sgate_, my_, minv_, E, z);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};
      run("moe_combine", k, 2, gws, lws);
    }
    if (bprof) {
      stq_prof_layer_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_layer).count();
      if (L.il == hp.n_layer - 1)
        zlog::eprintf("basalt-prof: T=%d layers=%d experts=%llu bytes=%.2f GB, preload=%.1f ms upload(wait)=%.1f ms "
                      "route(read wait)=%.1f ms layer wall=%.1f ms\n",
                      T, hp.n_layer, (unsigned long long)stq_prof_experts_, stq_prof_bytes_ / 1e9, stq_prof_preload_ms_,
                      stq_prof_write_ms_, stq_prof_route_ms_, stq_prof_layer_ms_);
    }
  }
