// inferzero: the DeepSeek-V4.1-Flash vision encoder (mmproj projector type deepseek41v), built on zero/engine.h.
// A native-resolution ViT over 14x14 patches: RMSNorm pre-norms (weight only), fused qkv with a bias, full
// (non-causal) attention with a 2-D rotary of two 16-wide sections (row, then column, theta 10000), a SwiGLU FFN,
// no CLS and no learned position embedding; then the aligner: the patch grid zero-padded to a multiple of 3, every
// 3x3 block of patches side by side (torch's F.unfold order: channel, patch row, patch column) through a 2-layer
// GELU(erf) MLP into the language model's embedding space.
//
// What encode() returns is the block the model reads, in reading order (llama.cpp tools/mtmd models/deepseek4v.cpp
// and mtmd-subcontext.cpp's deepseek41v layout index; no pads and no pad row in v4.1):
//   [img_start] (n_llm_w cells + img_newline) * n_llm_h [img_end]
// one row per 42x42-pixel cell, a learned newline after every cell row, and the two learned sentinels around the
// whole block: n_llm_h * (n_llm_w + 1) + 2 rows, one placeholder token in the prompt for all of them.
//
// The image is resized the way llama.cpp's deepseek41v preprocessor does it: bicubic, aspect preserved, contained
// in the padded box, then centered on gray 127; the normalized pixels are rounded to bf16 as the reference's
// load_image does. The CPU only decodes, resizes and lays that out; the matrix products run on the engine's f16
// route (zero/kernels/ops_vit.cl vit_gemm_f16): the mmproj's bf16 weights, f32 activations and accumulation. Not
// the engine's int8 GEMM: DeepSeek-V4.1 is a MoE model, and the Qwen3-VL encoder learned there that one int8 pass
// drifts 10-23 % from f32 on photos (zero/vision_qwen3vl.h). Weights are uploaded on the first image, buffers grow
// with the largest image seen.
#pragma once
#include "engine.h"
#include "../src/gguf.h"
#include "../src/image.h"
#include "../src/quants.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

class VisionDeepSeek41V {
 public:
  int n_embd = 0, n_ff = 0, n_layer = 0, n_head = 0, patch = 14, merge = 3, n_out = 0, hd_ = 64;
  // Rows of the block: the cells of the merge grid, plus a newline per row and the two sentinels. max_tokens caps
  // the whole block (the model's own 1024); an image below clip.vision.image_min_pixels pixels is scaled up.
  // --image-min-tokens / --image-max-tokens override either (0: the mmproj's own value).
  int min_tokens = 0, max_tokens = 0;
  static constexpr int kBlockCap = 1024;  // (llama.cpp's dsv4_max_n_token: the model's own cap on the block)
  float eps = 1e-6f;
  double encode_ms = 0;  // last image, GPU part

  VisionDeepSeek41V(const std::string& path, Engine& eng) : f_(path), e_(eng) {
    if (f_.get_str("clip.projector_type") != "deepseek41v")
      throw std::runtime_error("mmproj: not a DeepSeek-V4.1 vision projector (deepseek41v)");
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 16);
    patch = (int)f_.get_int("clip.vision.patch_size", 14);
    merge = (int)f_.get_int("clip.vision.projector.scale_factor", 3);
    n_out = (int)f_.get_int("clip.vision.projection_dim", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    min_pixels_ = f_.get_int("clip.vision.image_min_pixels", 0);
    if (f_.get_float("clip.vision.swiglu_clamp", 0.0f) > 0.0f)
      throw std::runtime_error("mmproj: a clamped SwiGLU in the DeepSeek-V4.1 vision encoder is not supported");
    if (const auto* m = f_.get_floats("clip.vision.image_mean"))
      for (int c = 0; c < 3 && c < (int)m->size(); ++c) mean_[c] = (float)(*m)[c];
    if (const auto* s = f_.get_floats("clip.vision.image_std"))
      for (int c = 0; c < 3 && c < (int)s->size(); ++c) std_[c] = (float)(*s)[c];
    hd_ = n_head > 0 ? n_embd / n_head : 0;
    if (!shape_ok(n_embd, n_head, n_ff, n_out, patch, merge))
      throw std::runtime_error("mmproj: this DeepSeek-V4.1 vision shape is not supported on the GPU yet (embedding " +
                               std::to_string(n_embd) + ", heads " + std::to_string(n_head) + ", merge " +
                               std::to_string(merge) + ")");
  }

  // Whether this mmproj is a DeepSeek-V4.1 projector these kernels run (the shape checks of the constructor).
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.projector_type") != "deepseek41v") return false;
    if (g.get_float("clip.vision.swiglu_clamp", 0.0f) > 0.0f) return false;
    return shape_ok((int)g.get_int("clip.vision.embedding_length", 0),
                    (int)g.get_int("clip.vision.attention.head_count", 16),
                    (int)g.get_int("clip.vision.feed_forward_length", 0),
                    (int)g.get_int("clip.vision.projection_dim", 0),
                    (int)g.get_int("clip.vision.patch_size", 14),
                    (int)g.get_int("clip.vision.projector.scale_factor", 3));
  }
  // the head sizes vit_attn_rows runs with the 16-lane layout of the 485M encoder
  static bool head_ok(int hd) { return hd == 64; }

  // GPU memory the encoder takes for images of up to max_tokens block rows (weights + the buffers of reserve()).
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 14), M = g.get_int("clip.vision.projector.scale_factor", 3);
    const size_t out = g.get_int("clip.vision.projection_dim", 0), nh = g.get_int("clip.vision.attention.head_count", 16);
    const size_t Mc = max_tokens > 0 ? (size_t)max_tokens : 1024, Mp = (Mc * M * M + 127) / 128 * 128;
    const size_t Kp = (3 * P * P + 15) / 16 * 16, K1 = M * M * E;
    const size_t per = Kp * 4 + E * 4 + 8 + 2 * E * 4 + std::max(std::max(3 * E, F), E) * 4 + F * 4 +
                       std::max(E, out) * 4 + 3 * E * 2 + 3 * nh * 4;
    // (the sentinel embeddings stay on the host: three rows copied into the block)
    return enc_weight_bytes(g, {"v.", "mm."}, {"v.image_newline", "v.token_embd.img_start", "v.token_embd.img_end"}) +
           Mp * per + ((Mc + 15) / 16 * 16) * (K1 * 4 + out * 4);
  }

  // The rows an image of this size becomes, and the padded size it is resized to (multiples of patch pixels).
  int plan(int w, int h, int& W, int& H) const {
    grid(w, h, W, H);
    const int gw = (W / patch + merge - 1) / merge, gh = (H / patch + merge - 1) / merge;
    return gh * (gw + 1) + 2;
  }

  // Image -> n_tok x n_out embeddings (row-major); gw x gh is the cell grid (the ViT patch grid is merge times
  // each side). The rows are the block the model reads: [img_start] (cells + newline) * gh [img_end].
  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) {
    load();
    int W, H;
    grid(im.w, im.h, W, H);
    // PIL ImageOps.contain: the box keeps the aspect, the other side is rounded half to even; then a centered pad
    int nw = W, nh = H;
    const double im_ratio = (double)im.w / im.h, dest_ratio = (double)W / H;
    if (im_ratio != dest_ratio) {
      if (im_ratio > dest_ratio)
        nh = (int)std::nearbyint((double)im.h / im.w * W);
      else
        nw = (int)std::nearbyint((double)im.w / im.h * H);
    }
    const ImageRGB r = pad_gray(img::resize_bicubic(im, nw, nh), W, H);
    const int px = W / patch, py = H / patch, N = px * py, E = n_embd;
    const int K0 = 3 * patch * patch, Kp = (K0 + 15) / 16 * 16, K1 = merge * merge * E;
    gw = (px + merge - 1) / merge;
    gh = (py + merge - 1) / merge;
    const int Mc = gw * gh;
    n_tok = gh * (gw + 1) + 2;
    const int Mp = (N + 127) / 128 * 128, Mcap = (Mc + 15) / 16 * 16;
    reserve(Mp, Mcap);
    // patch m = (y, x) as the conv kernel wants it: (channel, patch row, patch column) with the column fastest,
    // normalized pixels rounded to bf16; the rotary position (row, column)
    std::vector<float> P((size_t)Mp * Kp, 0.0f), U((size_t)Mcap * K1, 0.0f);
    std::vector<int> pos((size_t)Mp * 2, 0);
#pragma omp parallel for
    for (int y = 0; y < py; ++y)
      for (int x = 0; x < px; ++x) {
        float* a = &P[(size_t)(y * px + x) * Kp];
        for (int c = 0; c < 3; ++c)
          for (int ky = 0; ky < patch; ++ky)
            for (int kx = 0; kx < patch; ++kx)
              a[kx + patch * ky + patch * patch * c] = bf16_round(
                  (r.px[((size_t)(y * patch + ky) * W + x * patch + kx) * 3 + c] / 255.0f - mean_[c]) / std_[c]);
        pos[2 * (y * px + x)] = y;
        pos[2 * (y * px + x) + 1] = x;
      }
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));

    gemm(bin_, Kp, patch_w_, x_, E, 0, false, Mp, N);
    add(x_, E, patch_b_, false, N);
    const float log2_base = (float)std::log2(10000.0);
    for (const Layer& l : L_) {
      rms(x_, l.ln1w, N, hn_);
      gemm(hn_, E, l.qkv, h_, 3 * E, 0, false, Mp, N);
      // bias, 2-D rotary, f16 q / K / V; f32 attention (as the Qwen3-VL encoder: an int8 attention was 7-9 % off)
      cl_kernel k = kern("vit_qkv_rope", "-DQD=" + std::to_string(hd_));
      int nh2 = n_head, mp = Mp;
      set_args(k, 0, h_, l.qkv_b, bpos_, nh2, log2_base, mp, q_, k_, v_);
      size_t g[2] = {(size_t)n_head * hd_ / 2, (size_t)N};
      e_.run("vit_qkv_rope", k, 2, g, nullptr);
      cl_kernel k2 = kern("vit_attn_rows", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd_) + " " + ardefs_);
      int n = N, nhead = n_head;
      set_args(k2, 0, q_, k_, v_, n, mp, nhead, o_);
      const size_t rows = (size_t)8 * arsg_;
      size_t g2[2] = {((size_t)N + rows - 1) / rows * rows, (size_t)n_head}, lw2[2] = {rows, 1};
      e_.run("vit_attn", k2, 2, g2, lw2);
      gemm(o_, E, l.out, x_, E, 0, true, Mp, N);  // (into the residual)
      add(x_, E, l.out_b, false, N);
      rms(x_, l.ln2w, N, hn_);
      gemm(hn_, E, l.gate, h_, n_ff, 0, false, Mp, N);
      gemm(hn_, E, l.up, u_, n_ff, 0, false, Mp, N);
      swiglu(h_, u_, n_ff, N, u_);
      gemm(u_, n_ff, l.down, x_, E, 0, true, Mp, N);
    }
    rms(x_, post_w_, N, o_);
    host_patch_.assign((size_t)N * E, 0.0f);
    CL_CHECK(clEnqueueReadBuffer(q, o_, CL_TRUE, 0, host_patch_.size() * 4, host_patch_.data(), 0, nullptr, nullptr));
    // the aligner's unfold: cell (cy, cx) holds the merge x merge patches at (merge cy + ky, merge cx + kx), each
    // patch's values in the im2col order channel, ky, kx; a cell past the patch grid keeps its zero pads (the MLP
    // still runs on them: they come out as rows of the block)
#pragma omp parallel for
    for (int t = 0; t < Mc; ++t) {
      const int cy = t / gw, cx = t % gw;
      float* d = &U[(size_t)t * K1];
      for (int ky = 0; ky < merge; ++ky) {
        const int gy = cy * merge + ky;
        if (gy >= py) continue;  // (a zero pad row)
        for (int kx = 0; kx < merge; ++kx) {
          const int gx = cx * merge + kx;
          if (gx >= px) continue;
          const float* s = &host_patch_[(size_t)(gy * px + gx) * E];
          for (int c = 0; c < E; ++c) d[c * merge * merge + ky * merge + kx] = s[c];
        }
      }
    }
    CL_CHECK(clEnqueueWriteBuffer(q, ua_, CL_TRUE, 0, U.size() * 4, U.data(), 0, nullptr, nullptr));
    gemm(ua_, K1, mm1_, hb_, n_out, 0, false, Mcap, Mc);
    bias_act(hb_, n_out, mm1_b_, 2, Mc);  // (GELU erf, as the reference's F.gelu)
    gemm(hb_, n_out, mm2_, o_, n_out, 0, false, Mcap, Mc);
    bias_act(o_, n_out, mm2_b_, 0, Mc);
    host_out_.assign((size_t)Mc * n_out, 0.0f);
    CL_CHECK(clEnqueueReadBuffer(q, o_, CL_TRUE, 0, host_out_.size() * 4, host_out_.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    // the block: [start] (the cells of a row, then the newline) * gh [end]
    std::vector<float> out((size_t)n_tok * n_out);
    float* w = out.data();
    auto put = [&](const float* row) {
      std::copy(row, row + n_out, w);
      w += n_out;
    };
    put(sent_[0].data());
    for (int y = 0; y < gh; ++y) {
      for (int x = 0; x < gw; ++x) put(&host_out_[(size_t)(y * gw + x) * n_out]);
      put(sent_[2].data());
    }
    put(sent_[1].data());
    return out;
  }

 private:
  GgufFile f_;
  Engine& e_;
  float mean_[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
  int64_t min_pixels_ = 0;

  struct FW {  // an f16 weight [N][K] on the GPU
    cl_mem w = nullptr;
    int N = 0, K = 0;
  };
  struct Layer {
    cl_mem ln1w, ln2w, qkv_b, out_b;
    FW qkv, out, gate, up, down;
  };
  bool loaded_ = false;
  std::vector<Layer> L_;
  FW patch_w_, mm1_, mm2_;
  cl_mem patch_b_ = nullptr, mm1_b_ = nullptr, mm2_b_ = nullptr, post_w_ = nullptr;
  std::vector<std::vector<float>> sent_;  // img_start, img_end, image_newline (host: three rows of the block)
  std::vector<float> host_patch_, host_out_;  // (host copies of the ViT's rows, then of the aligner's)
  int cap_ = 0, cap_cell_ = 0;            // rows the buffers hold
  cl_mem bin_ = nullptr, bpos_ = nullptr, x_ = nullptr, hn_ = nullptr, h_ = nullptr, u_ = nullptr, o_ = nullptr,
         q_ = nullptr, k_ = nullptr, v_ = nullptr, ua_ = nullptr, hb_ = nullptr;
  const int vcg_ = getenv("ARC_VCG") ? atoi(getenv("ARC_VCG")) : 1, vwgy_ = getenv("ARC_VWGY") ? atoi(getenv("ARC_VWGY")) : 8;
  const std::string vgdefs_ = getenv("ARC_VGDEFS") ? getenv("ARC_VGDEFS") : "";
  const int arsg_ = getenv("ARC_ARSG") ? atoi(getenv("ARC_ARSG")) : 4;  // sub-groups (of 8 query rows) per work-group
  const std::string ardefs_ = getenv("ARC_ARDEFS") ? getenv("ARC_ARDEFS") : "";

  // what these kernels run (vit_attn_rows' HD=64, the f16 GEMMs' 16-wide blocks; head 72 would need 9-wide lanes)
  static bool shape_ok(int E, int nh, int F, int out, int patch, int merge) {
    return E > 0 && nh > 0 && E % nh == 0 && head_ok(E / nh) && E % 16 == 0 && F % 16 == 0 && out % 16 == 0 &&
           merge >= 2 && merge * merge * (int64_t)E % 16 == 0 && patch > 0;
  }
  // the reference rounds the normalized input to bf16 (round to nearest even) before the ViT sees it
  static float bf16_round(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000;
    float o;
    memcpy(&o, &u, 4);
    return o;
  }
  static int align_up(int v, int a) { return (v + a - 1) / a * a; }

  // the pixel and token limits of a request (mtmd-model.cpp's deepseek41v): min_pixels scales small images up, the
  // block cap scales big ones down; a smaller cap lowers the upscale threshold with it
  void limits(int64_t& min_px, int& cap) const {
    const int64_t area = (int64_t)patch * patch * merge * merge;
    // (an image goes through the engine as one chunk, so the block cannot be wider than max_chunk)
    cap = std::min(max_tokens > 0 ? std::max(16, max_tokens) : kBlockCap, e_.max_chunk);
    min_px = min_tokens > 0 ? (int64_t)min_tokens * area : std::max<int64_t>(min_pixels_, 0);
    min_px = std::min(min_px, (int64_t)cap * area);
  }
  // plan_grid of mtmd-image.cpp (deepseek41v): the sides aligned up to the patch, and, when the block would not
  // fit, the largest aspect-preserving size whose n_llm_h * (n_llm_w + 1) + 2 rows do
  void grid(int width, int height, int& best_width, int& best_height) const {
    int64_t min_px;
    int cap;
    limits(min_px, cap);
    auto n_tokens = [&](int bh, int bw) {
      const int n_llm_h = (bh / patch + merge - 1) / merge, n_llm_w = (bw / patch + merge - 1) / merge;
      return n_llm_h * (n_llm_w + 1) + 2;
    };
    if (width < 1) width = 1;
    if (height < 1) height = 1;
    if (min_px > 0 && (int64_t)width * height < min_px) {
      const double ratio = std::sqrt((double)min_px / ((double)width * (double)height));
      width = (int)(width * ratio);
      height = (int)(height * ratio);
    }
    best_width = std::max(align_up(width, patch), patch);
    best_height = std::max(align_up(height, patch), patch);
    if (n_tokens(best_height, best_width) > cap) {
      const double ratio = (double)height / width;
      const double max_w_f = std::sqrt((cap - 2) / ratio + 0.25) - 0.5;
      const double max_h_f = max_w_f * ratio;
      const int cell = patch * merge;
      if (max_w_f < 1.0) {
        best_height = (cap - 2) / 2 * cell;
        best_width = cell;
      } else if (max_h_f < 1.0) {
        best_height = cell;
        best_width = (cap - 3) * cell;
      } else {
        const double beta = std::min(std::floor(max_w_f) * cell / width, std::floor(max_h_f) * cell / height);
        best_height = (int)std::floor(height * beta / patch) * patch;
        best_width = (int)std::floor(width * beta / patch) * patch;
      }
      if (n_tokens(best_height, best_width) > cap)
        throw std::runtime_error("vision: this image does not fit the " + std::to_string(cap) + "-row block cap");
    }
  }
  // the resized image centered on a gray-127 box (PIL ImageOps.pad; python's round is half to even)
  static ImageRGB pad_gray(const ImageRGB& r, int W, int H) {
    if (r.w == W && r.h == H) return r;
    ImageRGB o;
    o.w = W;
    o.h = H;
    o.px.assign((size_t)W * H * 3, 127);
    const int ox = (int)std::nearbyint((W - r.w) * 0.5), oy = (int)std::nearbyint((H - r.h) * 0.5);
    for (int y = 0; y < r.h; ++y)
      memcpy(&o.px[((size_t)(oy + y) * W + ox) * 3], &r.px[(size_t)y * r.w * 3], (size_t)r.w * 3);
    return o;
  }

  std::vector<float> host(const std::string& name) const {
    const GgufTensor& t = f_.get(name);
    std::vector<float> v(t.nelements());
    dequant_row(t.type, t.data, (int)v.size(), v.data());
    return v;
  }
  cl_mem f32(const std::string& name) {
    const std::vector<float> v = host(name);
    return e_.buf(v.size() * 4, v.data());
  }
  FW f16(const std::vector<float>& v, int N, int K) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_fp16(v[i]);
    FW w;
    w.w = e_.buf(h.size() * 2, h.data());
    w.N = N;
    w.K = K;
    return w;
  }
  FW f16(const std::string& name) {
    const GgufTensor& t = f_.get(name);
    return f16(host(name), (int)t.dims[1], (int)t.dims[0]);
  }
  void load() {
    if (loaded_) return;
    const int K0 = 3 * patch * patch, Kp = (K0 + 15) / 16 * 16;
    {
      // the conv kernel [patch][patch][3][n_embd] is a linear over the flattened patch (column fastest); the f16
      // GEMM reads 16 values at a time, so its rows are padded to a multiple of 16 (zeros: no change to a sum)
      std::vector<float> w = host("v.patch_embd.weight");
      if (w.size() != (size_t)n_embd * K0)
        throw std::runtime_error("mmproj: the DeepSeek-V4.1 patch embedding is not " + std::to_string(n_embd) +
                                 " x 3x" + std::to_string(patch) + "x" + std::to_string(patch));
      if (Kp != K0) {
        std::vector<float> p((size_t)n_embd * Kp, 0.0f);
        for (int n = 0; n < n_embd; ++n) memcpy(&p[(size_t)n * Kp], &w[(size_t)n * K0], (size_t)K0 * 4);
        w = std::move(p);
      }
      patch_w_ = f16(w, n_embd, Kp);
    }
    patch_b_ = f32("v.patch_embd.bias");
    for (int il = 0; il < n_layer; ++il) {
      const std::string p = "v.blk." + std::to_string(il) + ".";
      Layer l;
      l.ln1w = f32(p + "ln1.weight");
      l.ln2w = f32(p + "ln2.weight");
      l.qkv = f16(p + "attn_qkv.weight");
      l.qkv_b = f32(p + "attn_qkv.bias");
      l.out = f16(p + "attn_out.weight");
      l.out_b = f32(p + "attn_out.bias");
      l.gate = f16(p + "ffn_gate.weight");
      l.up = f16(p + "ffn_up.weight");
      l.down = f16(p + "ffn_down.weight");
      if (l.qkv.K != n_embd || l.qkv.N != 3 * n_embd || l.out.K != n_embd || l.gate.K != n_embd ||
          l.gate.N != n_ff || l.up.N != n_ff || l.down.K != n_ff || l.down.N != n_embd)
        throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 vision encoder shapes at block " +
                                 std::to_string(il));
      L_.push_back(l);
    }
    post_w_ = f32("v.post_ln.weight");
    mm1_ = f16("mm.1.weight");
    mm1_b_ = f32("mm.1.bias");
    mm2_ = f16("mm.2.weight");
    mm2_b_ = f32("mm.2.bias");
    if (mm1_.K != merge * merge * n_embd || mm1_.N != n_out || mm2_.K != n_out || mm2_.N != n_out)
      throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 aligner shapes");
    sent_ = {host("v.token_embd.img_start"), host("v.token_embd.img_end"), host("v.image_newline")};
    for (const std::vector<float>& s : sent_)
      if ((int)s.size() != n_out) throw std::runtime_error("mmproj: a DeepSeek-V4.1 sentinel is not " + std::to_string(n_out) + "-wide");
    loaded_ = true;
  }
  // buffers for Mp patch rows and Mc cell rows (grown as needed: the smaller set released first)
  void reserve(int Mp, int Mc) {
    if (Mp <= cap_ && Mc <= cap_cell_) return;
    Mp = std::max(Mp, cap_);
    Mc = std::max(Mc, cap_cell_);
    const size_t E = n_embd, F = n_ff, Kp = (3 * (size_t)patch * patch + 15) / 16 * 16, K1 = (size_t)merge * merge * E;
    for (cl_mem* m : {&bin_, &bpos_, &x_, &hn_, &h_, &u_, &o_, &q_, &k_, &v_, &ua_, &hb_}) e_.free_buf(*m);
    bin_ = e_.buf((size_t)Mp * Kp * 4);
    bpos_ = e_.buf((size_t)Mp * 8);
    x_ = e_.buf((size_t)Mp * E * 4);
    hn_ = e_.buf((size_t)Mp * E * 4);
    h_ = e_.buf((size_t)Mp * std::max<size_t>(3 * E, F) * 4);  // (the qkv rows, then the FFN's)
    u_ = e_.buf((size_t)Mp * F * 4);
    o_ = e_.buf((size_t)Mp * std::max<size_t>(E, n_out) * 4);
    q_ = e_.buf((size_t)Mp * E * 2);
    k_ = e_.buf((size_t)Mp * E * 2 + 64);  // (+64: the 16-lane vit_attn_rows reads a block past the last row)
    v_ = e_.buf((size_t)Mp * E * 2 + 64);
    ua_ = e_.buf((size_t)Mc * K1 * 4);
    hb_ = e_.buf((size_t)Mc * n_out * 4);
    cap_ = Mp;
    cap_cell_ = Mc;
  }
  cl_kernel kern(const char* name, const std::string& defs) { return e_.kernel("ops", "-DVIT " + defs, name); }
  // C[:, c_off : c_off + w.N] (+)= A[rows][K] * W^T for M (padded, a multiple of 16) rows, n of them stored
  void gemm(cl_mem A, int lda, const FW& w, cl_mem C, int ldc, int c_off, bool acc, int M, int n) {
    e_.gemm_body(gemm::OpKind::F16, "vit_gemm", gemm::Route::VitF16, [&] {  // (the shared layer, zero/gemm/layer.h)
      cl_kernel k = kern("vit_gemm_f16", "-cl-intel-256-GRF-per-thread " + vgdefs_);
      int ld = lda, K = w.K, lc = ldc, co = c_off, ac = acc ? 1 : 0, mv = n;
      set_args(k, 0, A, ld, w.w, K, C, lc, co, ac, mv);
      const int vtm = vgdefs_.find("-DVTM=") != std::string::npos ? atoi(vgdefs_.c_str() + vgdefs_.find("-DVTM=") + 6) : 16;
      const int tiles = M / vtm;
      int wgy = vwgy_, cg = vcg_;
      while (tiles % wgy) wgy /= 2;
      while ((w.N / 16) % cg) cg /= 2;
      size_t g[2] = {(size_t)w.N, (size_t)tiles}, lw[2] = {(size_t)16 * cg, (size_t)wgy};
      e_.run("vit_gemm", k, 2, g, lw);
    });
  }
  // RMSNorm (weight, no bias) of the n valid rows into `out` (f32)
  void rms(cl_mem x, cl_mem w, int n, cl_mem out) {
    cl_kernel k = kern("vit_rms", "");
    int E = n_embd;
    float ep = eps;
    set_args(k, 0, x, E, w, ep, out);
    size_t g[2] = {256, (size_t)n}, lw[2] = {256, 1};
    e_.run("vit_rms", k, 2, g, lw);
  }
  // out[m][n] = silu(g[m][n]) * u[m][n]
  void swiglu(cl_mem g, cl_mem u, int F, int n, cl_mem out) {
    cl_kernel k = kern("vit_swiglu", "");
    int ff = F;
    set_args(k, 0, g, u, ff, out);
    size_t g2[2] = {(size_t)F, (size_t)n};
    e_.run("vit_swiglu", k, 2, g2, nullptr);
  }
  // gelu: 1 tanh, 2 erf (0: only the bias)
  void bias_act(cl_mem x, int N, cl_mem b, int gelu, int n) {
    cl_kernel k = kern("vit_bias_act", "");
    int nn = N;
    set_args(k, 0, x, nn, b, gelu);
    size_t g[2] = {(size_t)N, (size_t)n};
    e_.run("vit_bias_act", k, 2, g, nullptr);
  }
  void add(cl_mem x, int N, cl_mem a, bool per_row, int n) {
    cl_kernel k = kern("vit_add", "");
    int nn = N, pr = per_row ? 1 : 0;
    set_args(k, 0, x, nn, a, pr);
    size_t g[2] = {(size_t)N, (size_t)n};
    e_.run("vit_add", k, 2, g, nullptr);
  }
};
