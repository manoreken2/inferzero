// inferzero: the Gemma 4 vision encoder (gemma4v) on one image, for tools/gemma4v_ref (the f32 reference):
// writes <image>.g4v.bin (n_tok x n_out f32 embeddings) and <image>.g4v.rgb (the resized pixels).
// ARC_VIS_LM=file: then the model itself on "<image> Describe this image in detail." (Gemma 4 chat turns): 32 greedy
// steps, their log-probs (f32, vocab per step) to file and the chosen tokens to file.tok; ARC_VIS_LM_FORCE=file.tok
// takes those tokens instead of its own (teacher forcing): the KL between two runs' files (an encoder variant against
// the f32 one) is the encoder's effect on what the model says. ARC_VIS_EMB=file: the embeddings from that file (as
// written here or by tools/gemma4v_ref REF_VOUT) instead of the encoder's, for the model run.
// A Qwen3-VL mmproj (Qwen3.5 / 3.6 / 3.8): the same timing (ARC_PROF) and ARC_VIS_LM / ARC_VIS_LM_FORCE model run, the
// image placed as the server places it (causal rows, M-RoPE positions, the rotary shift after it); no .g4v files.
// Qwen4 (its system turn first, reasoning off) also writes, for tools/ref_forward (REF_EMB, REF_POS, REF_ALL):
// <image>.q4v.bin (the image rows, REF_EMB's header), .q4v.ids (the prompt, the image rows as ple.image_token_id, then
// the steps' tokens but the last) and .q4v.pos (every position's t, h, w), and prints REF_ALL_FROM.
// A DeepSeek-V4.1 mmproj (deepseek41v): the encoder timed the same way (ARC_PROF prints the per-kernel split), the
// rows' mean / sd / min / max, and ARC_DS41V_OUT=file writes them (header n_tok, n_out, gw * 65536 + gh; f32 rows) for
// a comparison with another implementation. No model run here: the engine part is what the server runs (one image, one
// chunk of its rows: zero/vision_deepseek41v.h, docs/deepseek41-spec.md "Images").
// ARC_VIS_STATE=file (Qwen): the first run saves the prompt's state there, the next loads it in place of the prompt
// (a saved image conversation continued in a fresh process, as the server's session cache does): the same .lm files.
// --no-image (Qwen): the same words without the image's rows.
// ARC_VIS_TEXT=file (Qwen): that text after "Describe this image in detail", a longer prompt; ARC_VIS_CTX=n: the context.
// An audio clip (.wav / .mp3 ...) with a Gemma 4 mmproj that hears (gemma4ua: 12B, gemma4a: E2B / E4B): the clip
// encoded as the server encodes it, then always the model run of ARC_VIS_LM (default <clip>.g4a.lm) on
// "<audio> Transcribe ..." with the rows in causal pieces of max_chunk, as the server feeds them: 48 greedy steps, or
// with ARC_AUDIO_REPLY=text that reply's tokens forced (the text printed; log-probs per step to the file). For
// tools/ref_forward (REF_EMB, REF_ALL): <clip>.g4a.bin (header n_tok, n_out, the first row's position; f32 rows) and
// <clip>.g4a.ids (the prompt with 0 at the audio rows, then the steps' tokens but the last). ARC_AUDIO_PREP=1 (gemma4ua,
// whose encoder runs on the CPU): only those two files, with ARC_AUDIO_REPLY, no GPU (the reference can run first).
// ARC_AUDIO_EMB=file: the model run on rows from that file (same header; e.g. tools/gemma4a_ref's <clip>.g4a.ref.bin).
// --gpus N [--split layer] (Qwen): the model split as serverz splits it, the encoder on GPU 0 (ARC_TP_SIM=1: on one
// GPU): its .lm file against one GPU's. --inline (Qwen): text and image in one pass, as the server sends them to a
// model without a drafter (Engine::set_media); else the image as rows of its own (forward_embd), as with --mtp.
// usage: vision_testz model.gguf mmproj.gguf image.(png|jpg) [max_tokens] [--gpus N [--split layer]] [--inline]
//        vision_testz model.gguf mmproj.gguf clip.(wav|mp3|...)
#include "engine.h"
#include "mgpu/engine_pp.h"
#include "mgpu/engine_tp.h"
#include "audio_gemma4a.h"
#include "vision_gemma4v.h"
#include "vision_qwen3vl.h"
#include "vision_deepseek41v.h"
#include "../src/audio.h"
#include "../src/tokenizer.h"
#include <cmath>
#include <cstdio>

// 32 greedy (or forced) steps from logits l, their log-probs to lm and the tokens to lm.tok; the text printed
static std::vector<int> lm_steps(Engine& eng, const Tokenizer& tok, std::vector<float> l, const char* lm) {
  std::vector<int> steps;
  std::vector<int> forced;
  if (const char* ff = getenv("ARC_VIS_LM_FORCE")) {
    FILE* f = fopen(ff, "rb");
    if (!f) throw std::runtime_error("cannot open ARC_VIS_LM_FORCE");
    for (int t; fread(&t, 4, 1, f) == 1;) forced.push_back(t);
    fclose(f);
  }
  FILE* fl = fopen(lm, "wb");
  FILE* ft = fopen((std::string(lm) + ".tok").c_str(), "wb");
  std::string text;
  for (int step = 0; step < 32; ++step) {
    const double mx = *std::max_element(l.begin(), l.end());
    double z = 0;
    for (float v : l) z += std::exp((double)v - mx);
    std::vector<float> lp(l.size());
    for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
    fwrite(lp.data(), 4, lp.size(), fl);
    const int t = step < (int)forced.size() ? forced[step] : (int)(std::max_element(l.begin(), l.end()) - l.begin());
    fwrite(&t, 4, 1, ft);
    steps.push_back(t);
    text += tok.piece(t);
    l = eng.forward(&t, 1);
  }
  fclose(fl);
  fclose(ft);
  printf("model: %s\n", text.c_str());
  return steps;
}

// The whole prompt in one forward(), the image's rows and every position given (Engine::set_media), as server_chat.h
// sends it; shift: the rotary positions' after the image
static std::vector<float> in_text_prompt(Engine& eng, const std::vector<int>& pre, const std::vector<int>& post,
                                         const std::vector<float>& emb, const std::vector<int>& rp, int shift) {
  const size_t t = pre.size(), n_tok = rp.size() / 3, E = emb.size() / n_tok;
  std::vector<int> ids = pre;
  ids.insert(ids.end(), n_tok, -1);  // (a placeholder, as the server's)
  ids.insert(ids.end(), post.begin(), post.end());
  std::vector<const float*> rows(ids.size(), nullptr);
  std::vector<int> ps(ids.size() * 3);
  for (size_t j = 0; j < ids.size(); ++j) {
    const bool img = j >= t && j < t + n_tok;
    if (img) rows[j] = emb.data() + (j - t) * E;
    for (int c = 0; c < 3; ++c) ps[3 * j + c] = img ? rp[3 * (j - t) + c] : (int)j + (j < t ? 0 : shift);
  }
  eng.set_media(ids.data(), ids.size(), &rows, &ps);
  const std::vector<float> l = eng.forward(ids.data(), (int)ids.size());
  eng.clear_media();
  return l;
}

static int qwen_main(Engine& eng, const char* mmproj, const ImageRGB& im, const char* image, bool in_text,
                     bool no_image) {
  VisionQwen3VL vis(mmproj, eng);
  int n_tok = 0, gw = 0, gh = 0;
  std::vector<float> emb = vis.encode(im, n_tok, gw, gh);
  eng.profile = getenv("ARC_PROF") != nullptr;
  emb = vis.encode(im, n_tok, gw, gh);  // (the second run: kernels built)
  printf("image %dx%d -> %d tokens (%d x %d), GPU encoder %.1f ms\n", im.w, im.h, n_tok, gw, gh, vis.encode_ms);
  if (eng.profile) {
    std::vector<std::pair<double, std::string>> rows;
    double total = 0;
    for (auto& [n, ms] : eng.prof_ms) { total += ms; rows.push_back({ms, n}); }
    std::sort(rows.rbegin(), rows.rend());
    for (auto& [ms, n] : rows) printf("  %-14s %9.1f ms  %5.1f%%  (%d launches)\n", n.c_str(), ms, 100 * ms / total, eng.prof_n[n]);
  }
  eng.profile = false;
  if (const char* lm = getenv("ARC_VIS_LM")) {
    Tokenizer tok(eng.gguf());
    eng.reset();
    eng.rope_shift = 0;
    // (Qwen4: its template's system turn always comes first; reasoning off, as the closed <think> below)
    const std::string sys = eng.hp.qwen4 ? "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" : "";
    const std::vector<int> pre = tok.encode(sys + "<|im_start|>user\n<|vision_start|>", true);
    // (ARC_VIS_TEXT=file: that text after the request, as a longer conversation; UTF-8)
    std::string extra;
    if (const char* tf = getenv("ARC_VIS_TEXT")) {
      FILE* f = fopen(tf, "rb");
      if (!f) throw std::runtime_error("cannot open ARC_VIS_TEXT");
      char buf[65536];
      for (size_t k; (k = fread(buf, 1, sizeof buf, f)) > 0;) extra.append(buf, k);
      fclose(f);
      extra = ", then say how it relates to this text:\n\n" + extra;
    }
    const std::vector<int> post = tok.encode("<|vision_end|>Describe this image in detail" + extra +
                                                 (extra.empty() ? "." : "") +
                                                 "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    if (no_image) {  // (the same words alone: what a split changes without the image)
      std::vector<int> ids = pre;
      ids.insert(ids.end(), post.begin(), post.end());
      printf("prompt: %zu tokens, no image\n", ids.size());
      lm_steps(eng, tok, eng.forward(ids.data(), (int)ids.size()), lm);
      return 0;
    }
    printf("prompt: %zu + %d image + %zu tokens\n", pre.size(), n_tok, post.size());
    if (!in_text) eng.forward(pre.data(), (int)pre.size());
    const int t = (int)pre.size();  // (t, t + row, t + column), as the server writes them
    std::vector<int> rp((size_t)n_tok * 3);
    for (int i = 0; i < n_tok; ++i) {
      rp[3 * i] = t;
      rp[3 * i + 1] = t + i / gw;
      rp[3 * i + 2] = t + i % gw;
    }
    // (ARC_VIS_STATE=file: a saved image conversation, as the server's session cache keeps one. No file yet: the
    //  prompt's state is saved there with its last logits after the prompt; the file there: the prompt is not run,
    //  the state and logits are loaded instead (a fresh process, its image encoded as the server would) and the
    //  steps go on from them. The two runs' .lm files are then the same bit for bit)
    const char* sf = getenv("ARC_VIS_STATE");
    FILE* fin = sf ? fopen(sf, "rb") : nullptr;
    std::vector<float> l0;
    if (fin) {
      eng.reset();
      int32_t nl = 0;
      const bool ok = fread(&nl, 4, 1, fin) == 1 && nl == eng.hp.n_vocab &&
                      (l0.resize(nl), fread(l0.data(), 4, l0.size(), fin) == l0.size()) && eng.load_state(fin);
      fclose(fin);
      if (!ok) throw std::runtime_error("ARC_VIS_STATE: cannot load " + std::string(sf));
      printf("loaded the saved conversation from %s at position %d\n", sf, eng.pos);
    } else {
      if (in_text) {
        l0 = in_text_prompt(eng, pre, post, emb, rp, std::max(gw, gh) - n_tok);
      } else {
        eng.forward_embd(emb.data(), n_tok, false, false, rp.data());
        eng.rope_shift = std::max(gw, gh) - n_tok;
        l0 = eng.forward(post.data(), (int)post.size());
      }
      if (sf) {
        FILE* fo = fopen(sf, "wb");
        const int32_t nl = (int32_t)l0.size();
        const bool ok = fo && fwrite(&nl, 4, 1, fo) == 1 && fwrite(l0.data(), 4, l0.size(), fo) == l0.size() &&
                        eng.save_state(fo, eng.pos);
        if (fo) fclose(fo);
        if (!ok) throw std::runtime_error("ARC_VIS_STATE: cannot save " + std::string(sf) + " (precise mode saves none: ARC_FN_PRECISE=0)");
        printf("saved the conversation to %s at position %d\n", sf, eng.pos);
      }
    }
    eng.rope_shift = std::max(gw, gh) - n_tok;  // (as the server sets it from the request's images)
    const std::vector<int> steps = lm_steps(eng, tok, l0, lm);
    if (eng.hp.qwen4) {
      // for tools/ref_forward (REF_EMB, REF_POS, REF_ALL; 2026-12-04): <image>.q4v.bin the image rows (header n_tok,
      // n_out, the first row's position), .q4v.ids the prompt (the image rows as ple.image_token_id, the id the
      // n-gram hash takes for them) and the steps' tokens but the last, .q4v.pos every position's (t, h, w)
      const std::string base = std::string(image) + ".q4v";
      std::vector<int> ids = pre;
      ids.insert(ids.end(), (size_t)n_tok, eng.hp.ple_img >= 0 ? eng.hp.ple_img : 0);
      ids.insert(ids.end(), post.begin(), post.end());
      const size_t n_prompt = ids.size();
      ids.insert(ids.end(), steps.begin(), steps.end() - 1);
      std::vector<int> ps(ids.size() * 3);
      for (size_t j = 0; j < ids.size(); ++j) {
        const bool img = j >= (size_t)t && j < (size_t)(t + n_tok);
        const int sh = j >= (size_t)(t + n_tok) ? eng.rope_shift : 0;
        ps[3 * j] = img ? rp[3 * (j - t)] : (int)j + sh;
        ps[3 * j + 1] = img ? rp[3 * (j - t) + 1] : (int)j + sh;
        ps[3 * j + 2] = img ? rp[3 * (j - t) + 2] : (int)j + sh;
      }
      const int hd[3] = {n_tok, eng.hp.n_embd, t};
      FILE* fb = fopen((base + ".bin").c_str(), "wb");
      FILE* fi = fopen((base + ".ids").c_str(), "w");
      FILE* fp = fopen((base + ".pos").c_str(), "wb");
      if (!fb || !fi || !fp) throw std::runtime_error("cannot write " + base + ".*");
      fwrite(hd, 4, 3, fb);
      fwrite(emb.data(), 4, emb.size(), fb);
      for (size_t j = 0; j < ids.size(); ++j) fprintf(fi, j ? ",%d" : "%d", ids[j]);  // (ref_forward's @file form)
      fwrite(ps.data(), 4, ps.size(), fp);
      fclose(fb);
      fclose(fi);
      fclose(fp);
      printf("%s.bin / .ids / .pos: %zu positions, the steps from REF_ALL_FROM=%zu\n", base.c_str(), ids.size(), n_prompt - 1);
    }
  }
  return 0;
}

// The clip's rows and the prompt around them; writes <clip>.g4a.bin and, once the steps' tokens are known, .g4a.ids.
struct AudioCase {
  std::vector<float> emb;
  int n_tok = 0, n_out = 0;
  std::vector<int> pre, post, forced;
  AudioCase(GemmaAudioEncoder& enc, const Tokenizer& tok, const std::string& clip) {
    const std::vector<float> s16 = audio::decode_16k_file(clip);
    if (const char* wv = getenv("ARC_AUDIO_WAV")) {  // (the decoded clip as 16-bit 16 kHz WAV: for llama.cpp, which reads no AAC)
      FILE* fw = fopen(wv, "wb");
      const uint32_t n = (uint32_t)s16.size() * 2, rate = 16000, br = 32000, chunk = 36 + n, fmt_len = 16;
      const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
      fwrite("RIFF", 1, 4, fw); fwrite(&chunk, 4, 1, fw); fwrite("WAVEfmt ", 1, 8, fw); fwrite(&fmt_len, 4, 1, fw);
      fwrite(&pcm, 2, 1, fw); fwrite(&ch, 2, 1, fw); fwrite(&rate, 4, 1, fw); fwrite(&br, 4, 1, fw);
      fwrite(&align, 2, 1, fw); fwrite(&bits, 2, 1, fw); fwrite("data", 1, 4, fw); fwrite(&n, 4, 1, fw);
      for (float v : s16) {
        const int16_t q = (int16_t)std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f);
        fwrite(&q, 2, 1, fw);
      }
      fclose(fw);
    }
    emb = enc.encode(s16, n_tok);
    n_out = enc.out_dim();
    printf("audio %.1f s -> %d tokens\n", s16.size() / 16000.0, n_tok);
    pre = tok.encode("<bos><|turn>user\n<|audio>", true);
    post = tok.encode(
        "<audio|>Transcribe the speech in this audio exactly as spoken. Reply with the transcription only.<turn|>\n"
        "<|turn>model\n", true);
    if (const char* r = getenv("ARC_AUDIO_REPLY")) forced = tok.encode(r, false);
    if (const char* ef = getenv("ARC_AUDIO_EMB")) {  // (rows from a file in place of the encoder's, e.g. tools/gemma4a_ref)
      FILE* fe = fopen(ef, "rb");
      int h[3] = {0, 0, 0};
      if (!fe || fread(h, 4, 3, fe) != 3 || h[0] != n_tok || h[1] != n_out ||
          fread(emb.data(), 4, emb.size(), fe) != emb.size())
        throw std::runtime_error("ARC_AUDIO_EMB: not this clip's rows");
      fclose(fe);
      printf("rows from %s\n", ef);
      return;  // (the encoder's .g4a.bin kept)
    }
    FILE* fo = fopen((clip + ".g4a.bin").c_str(), "wb");
    int hdr[3] = {n_tok, n_out, (int)pre.size()};
    fwrite(hdr, 4, 3, fo);
    fwrite(emb.data(), 4, emb.size(), fo);
    fclose(fo);
  }
  void write_ids(const std::string& clip, const std::vector<int>& steps) const {
    std::vector<int> ids = pre;
    ids.insert(ids.end(), n_tok, 0);
    ids.insert(ids.end(), post.begin(), post.end());
    printf("prompt %zu tokens (REF_ALL_FROM=%zu), %zu steps\n", ids.size(), ids.size() - 1, steps.size());
    if (!steps.empty()) ids.insert(ids.end(), steps.begin(), steps.end() - 1);
    FILE* fo = fopen((clip + ".g4a.ids").c_str(), "wb");
    for (size_t i = 0; i < ids.size(); ++i) fprintf(fo, i ? ",%d" : "%d", ids[i]);
    fclose(fo);
  }
};

static int audio_main(Engine& eng, const char* mmproj, const std::string& clip) {
  std::unique_ptr<GemmaAudioEncoder> enc;
  if (GgufFile(mmproj).get_str("clip.audio.projector_type", "") == "gemma4a") enc = std::make_unique<AudioGemma4A>(mmproj, eng);
  else enc = std::make_unique<AudioGemma4>(mmproj);
  if (enc->out_dim() != eng.hp.n_embd) throw std::runtime_error("the projector does not fit this model");
  Tokenizer tok(eng.gguf());
  const AudioCase c(*enc, tok, clip);
  eng.reset();
  eng.forward(c.pre.data(), (int)c.pre.size());
  for (int o = 0; o < c.n_tok;) {  // (causal pieces of max_chunk rows, as the server feeds audio)
    const int k = std::min(eng.max_chunk, c.n_tok - o);
    eng.forward_embd(c.emb.data() + (size_t)o * c.n_out, k, false, false);
    o += k;
  }
  std::vector<float> l = eng.forward(c.post.data(), (int)c.post.size());
  const char* lm = getenv("ARC_VIS_LM");
  FILE* fl = fopen(lm ? lm : (clip + ".g4a.lm").c_str(), "wb");
  std::vector<int> steps;
  std::string text;
  const int n_steps = c.forced.empty() ? 48 : (int)c.forced.size();
  for (int step = 0; step < n_steps; ++step) {
    const double mx = *std::max_element(l.begin(), l.end());
    double z = 0;
    for (float v : l) z += std::exp((double)v - mx);
    std::vector<float> lp(l.size());
    for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
    fwrite(lp.data(), 4, lp.size(), fl);
    const int t = c.forced.empty() ? (int)(std::max_element(l.begin(), l.end()) - l.begin()) : c.forced[step];
    steps.push_back(t);
    text += tok.piece((int)(std::max_element(l.begin(), l.end()) - l.begin()));  // (its own choice, also when forced)
    l = eng.forward(&t, 1);
  }
  fclose(fl);
  printf("model: %s\n", text.c_str());
  c.write_ids(clip, steps);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    zlog::eprintf("usage: vision_testz model.gguf mmproj.gguf image.(png|jpg) [max_tokens]\n");
    return 1;
  }
  try {
    EngineOptions eo;
    eo.ctx = getenv("ARC_VIS_CTX") ? atoi(getenv("ARC_VIS_CTX")) : 4096;  // (ARC_VIS_CTX: another context, e.g. a server's)
    eo.min_chunk = 2048;  // (an image in one chunk, as the server sets for Gemma with an image projector)
    std::string ext = std::filesystem::path(argv[3]).extension().string();
    for (char& c : ext) c = (char)tolower((unsigned char)c);
    const bool audio = ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" && ext != ".bmp" && ext != ".gif";
    if (audio && getenv("ARC_AUDIO_PREP")) {  // (gemma4ua on the CPU: the reference's files without the GPU)
      AudioGemma4 enc(argv[2]);
      const GgufFile mf(argv[1]);
      const Tokenizer tok(mf);
      const AudioCase c(enc, tok, argv[3]);
      c.write_ids(argv[3], c.forced);
      return 0;
    }
    int gpus = 1;
    bool layer = false, in_text = false, no_image = false;
    for (int i = 4; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--gpus" && i + 1 < argc) gpus = atoi(argv[++i]);
      else if (a == "--split" && i + 1 < argc) layer = std::string(argv[++i]) == "layer";
      else if (a == "--inline") in_text = true;
      else if (a == "--no-image") no_image = true;
    }
    std::unique_ptr<TpEngine> tp;
    std::unique_ptr<PpEngine> pp;
    std::unique_ptr<Engine> one;
    if (gpus > 1 && layer) pp.reset(new PpEngine(argv[1], eo, gpus)), pp->serve();
    else if (gpus > 1) tp.reset(new TpEngine(argv[1], eo, gpus)), tp->serve();
    else one.reset(new Engine(argv[1], eo));
    Engine& eng = tp ? tp->shard(0) : pp ? pp->last() : *one;
    if (audio) return audio_main(eng, argv[2], argv[3]);
    std::vector<uint8_t> bytes;
    {
      FILE* f = fopen(argv[3], "rb");
      if (!f) throw std::runtime_error("cannot open image");
      fseek(f, 0, SEEK_END);
      bytes.resize(ftell(f));
      fseek(f, 0, SEEK_SET);
      if (fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) throw std::runtime_error("cannot read image");
      fclose(f);
    }
    if (VisionDeepSeek41V::usable(GgufFile(argv[2]))) {  // (DeepSeek-V4.1: the ViT + aligner, one image as one chunk)
      VisionDeepSeek41V vis(argv[2], eng);
      if (argc > 4) vis.max_tokens = atoi(argv[4]);
      const ImageRGB im = img::decode(bytes);
      int n_tok = 0, gw = 0, gh = 0;
      vis.plan(im.w, im.h, gw, gh);
      std::vector<float> e = vis.encode(im, n_tok, gw, gh);
      eng.profile = getenv("ARC_PROF") != nullptr;
      e = vis.encode(im, n_tok, gw, gh);  // (the second run: kernels built)
      printf("image %dx%d -> %dx%d cells of %d pixels, %d rows, GPU encoder %.1f ms\n", im.w, im.h, gw, gh,
             vis.patch * vis.merge, n_tok, vis.encode_ms);
      double mn = e[0], mx = e[0], s = 0, s2 = 0;
      for (float v : e) {
        mn = std::min<double>(mn, v);
        mx = std::max<double>(mx, v);
        s += v;
        s2 += (double)v * v;
      }
      const double n = (double)e.size(), mean = s / n;
      printf("rows: mean %.4f, sd %.4f, min %.4f, max %.4f\n", mean, std::sqrt(s2 / n - mean * mean), mn, mx);
      if (eng.profile) {
        double total = 0;
        std::vector<std::pair<double, std::string>> rows;
        for (auto& [nm, ms] : eng.prof_ms) {
          total += ms;
          rows.push_back({ms, nm});
        }
        std::sort(rows.rbegin(), rows.rend());
        for (auto& [ms, nm] : rows)
          printf("  %-14s %9.1f ms  %5.1f%%  (%d launches)\n", nm.c_str(), ms, 100 * ms / total, eng.prof_n[nm]);
      }
      if (const char* of = getenv("ARC_DS41V_OUT")) {  // (the rows for a comparison: llama.cpp's llama-mtmd-debug)
        FILE* fo = fopen(of, "wb");
        const int hdr[3] = {n_tok, vis.n_out, gw * 65536 + gh};
        fwrite(hdr, 4, 3, fo);
        fwrite(e.data(), 4, e.size(), fo);
        fclose(fo);
        printf("%s: %d x %d\n", of, n_tok, vis.n_out);
      }
      return 0;
    }
    if (VisionQwen3VL::usable(GgufFile(argv[2]))) {
      std::vector<uint8_t> b;
      FILE* f = fopen(argv[3], "rb");
      if (!f) throw std::runtime_error("cannot open image");
      fseek(f, 0, SEEK_END);
      b.resize(ftell(f));
      fseek(f, 0, SEEK_SET);
      if (fread(b.data(), 1, b.size(), f) != b.size()) throw std::runtime_error("cannot read image");
      fclose(f);
      return qwen_main(eng, argv[2], img::decode(b), argv[3], in_text, no_image);
    }
    VisionGemma4V vis(argv[2], eng);
    if (argc > 4 && argv[4][0] != '-') vis.min_tokens = vis.max_tokens = atoi(argv[4]);
    const ImageRGB im = img::decode(bytes);
    int n_tok, W, H;
    vis.plan(im.w, im.h, W, H);
    std::vector<float> gpu = vis.encode(im, n_tok);
    eng.profile = getenv("ARC_PROF") != nullptr;  // (ARC_PROF=1: GPU time per kernel of the second run)
    gpu = vis.encode(im, n_tok);  // (the second run: kernels built)
    printf("image %dx%d -> %dx%d, %d tokens, GPU encoder %.1f ms\n", im.w, im.h, W, H, n_tok, vis.encode_ms);
    if (eng.profile) {
      double total = 0;
      std::vector<std::pair<double, std::string>> rows;
      for (auto& [n, ms] : eng.prof_ms) { total += ms; rows.push_back({ms, n}); }
      std::sort(rows.rbegin(), rows.rend());
      for (auto& [ms, n] : rows) printf("  %-14s %9.1f ms  %5.1f%%  (%d launches)\n", n.c_str(), ms, 100 * ms / total, eng.prof_n[n]);
    }
    const ImageRGB r = img::resize_bicubic(im, W, H);
    FILE* fo = fopen((std::string(argv[3]) + ".g4v.bin").c_str(), "wb");
    int hdr[3] = {n_tok, vis.n_out, 0};
    fwrite(hdr, 4, 3, fo);
    fwrite(gpu.data(), 4, gpu.size(), fo);
    fclose(fo);
    fo = fopen((std::string(argv[3]) + ".g4v.rgb").c_str(), "wb");
    int dim[2] = {W, H};
    fwrite(dim, 4, 2, fo);
    fwrite(r.px.data(), 1, r.px.size(), fo);
    fclose(fo);
    if (const char* lm = getenv("ARC_VIS_LM")) {
      Tokenizer tok(eng.gguf());
      std::vector<int> forced;
      if (const char* ff = getenv("ARC_VIS_LM_FORCE")) {
        FILE* f = fopen(ff, "rb");
        if (!f) throw std::runtime_error("cannot open ARC_VIS_LM_FORCE");
        for (int t; fread(&t, 4, 1, f) == 1;) forced.push_back(t);
        fclose(f);
      }
      // (ARC_VIS_EMB: embeddings from a file for the model run, e.g. tools/gemma4v_ref REF_VOUT; the .g4v.bin above
      //  keeps the encoder's own)
      if (const char* ef = getenv("ARC_VIS_EMB")) {
        FILE* f = fopen(ef, "rb");
        int hd[3] = {0, 0, 0};
        if (!f || fread(hd, 4, 3, f) != 3 || hd[0] != n_tok || hd[1] != vis.n_out ||
            fread(gpu.data(), 4, gpu.size(), f) != gpu.size())
          throw std::runtime_error("ARC_VIS_EMB: not this image's embeddings");
        fclose(f);
      }
      eng.reset();
      const std::vector<int> pre = tok.encode("<bos><|turn>user\n<|image>", true);
      const std::vector<int> post = tok.encode("<image|>Describe this image in detail.<turn|>\n<|turn>model\n", true);
      eng.forward(pre.data(), (int)pre.size());
      eng.forward_embd(gpu.data(), n_tok, true, false);
      std::vector<float> l = eng.forward(post.data(), (int)post.size());
      FILE* fl = fopen(lm, "wb");
      FILE* ft = fopen((std::string(lm) + ".tok").c_str(), "wb");
      std::string text;
      for (int step = 0; step < 32; ++step) {
        const double mx = *std::max_element(l.begin(), l.end());
        double z = 0;
        for (float v : l) z += std::exp((double)v - mx);
        std::vector<float> lp(l.size());
        for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
        fwrite(lp.data(), 4, lp.size(), fl);
        const int t = step < (int)forced.size() ? forced[step] : (int)(std::max_element(l.begin(), l.end()) - l.begin());
        fwrite(&t, 4, 1, ft);
        text += tok.piece(t);
        l = eng.forward(&t, 1);
      }
      fclose(fl);
      fclose(ft);
      printf("model: %s\n", text.c_str());
    }
  } catch (const std::exception& e) {
    zlog::eprintf("error: %s\n", e.what());
    return 1;
  }
  return 0;
}
