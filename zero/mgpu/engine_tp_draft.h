// The tensor split's MTP draft step: GPU 0 runs the block and each shard applies its vocabulary slice.
  std::vector<float> mtp_row_scratch_;
  static bool mtp_trace_on() {  // (ARC_MTP_TRACE=1: the split drafter's placement and draft-id lines)
    static const bool e = getenv("ARC_MTP_TRACE") && atoi(getenv("ARC_MTP_TRACE")) != 0;
    return e;
  }
  std::vector<int> mtp_draft_split(int tok, int max_drafts) {
    const int r = opt.tp_rank, E = hp.n_embd;
    const size_t W4 = mtp_hw() * 4;
    std::vector<int> toks;
    int np = 0;
    if (r == 0) {  // (the pending accepted drafts' rows and tok's, as the one-GPU path)
      toks = pend_toks_;
      np = (int)toks.size();
      if (np) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hpend_, hfin_, 0, 0, np * W4, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, np * W4, W4, 0, nullptr, nullptr));
      toks.push_back(tok);
      pend_toks_.clear();
    }
    max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, kMaxDrafts));
    if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
    std::vector<int> drafts;
    const size_t nl = (size_t)n_logits();
    mtp_logits_host_.resize(nl);
    mtp_row_scratch_.resize((size_t)E);
    for (int k = 0;; ++k) {
      if (r == 0) {
        if (k == 0) mtp_rows(toks.data(), hfin_, np + 1, pos - np, true, mtp_h_);
        else mtp_rows(&drafts.back(), mtp_h_, 1, pos + 1 + (k - 1), true, mtp_h_);
        const cl_mem row = hp.hc ? hco_ : mtp_x_;
        const size_t at = hp.hc ? 0 : (size_t)(k == 0 ? np : 0) * W4;
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, row, CL_TRUE, at, (size_t)E * 4, mtp_row_scratch_.data(), 0, nullptr,
                                     nullptr));
      }
      mtp_row_exchange(r == 0);  // (GPU 0's row to every shard, a barrier each side)
      if (r != 0) {
        if (hp.hc) {
          const int saved_T = cur_T_;
          cur_T_ = 1;
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, hco_, CL_TRUE, 0, (size_t)E * 4, mtp_row_scratch_.data(), 0, nullptr,
                                        nullptr));
          // (head_rows' last steps: GPU 0's row is past its head mixer)
          quant_rows(hco_, E, 16, 1, 1);
          linear("lm_head", lm_head_, 16, logits_, n_logits(), 0, 0, true);
          cur_T_ = saved_T;
        } else {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, W4, mtp_row_scratch_.data(), 0, nullptr, nullptr));
          head_rows(0, 1, shnorm_, nullptr);
        }
      }
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, nl * 4, mtp_logits_host_.data(), 0, nullptr, nullptr));
      const size_t at = logit_scan::first_max(mtp_logits_host_.data(), nl);  // (of equal values the lowest id here)
      const float mx = mtp_logits_host_[at];
      const int d = mtp_global_argmax(mx, (int)at, false);
      drafts.push_back(d);
      if ((int)drafts.size() >= max_drafts) break;
      // (not confident: one draft only)
      if (mtp_stop_agree(mx, logit_scan::exp_sum(mtp_logits_host_.data(), nl, mx))) break;
    }
    collect_profile();
    if (mtp_trace_on()) {
      static int mtp_debug_trace_steps = 0;
      if (mtp_debug_trace_steps < 300) {
        std::string ids;
        for (int id : drafts) {
          if (!ids.empty()) ids += ',';
          ids += std::to_string(id);
        }
        zlog::eprintf("MTP_DRAFT_IDS rank=%d step=%d ids=%s\n", opt.tp_rank, mtp_debug_trace_steps, ids.c_str());
      }
      ++mtp_debug_trace_steps;
    }
    return drafts;
  }
