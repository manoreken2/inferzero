// STQ-Trellis PAIR1 expert of a .basalt pack: checks the OpenCL kernels (zero/kernels/stq_pair.cl) against the CPU
// reference (src/stq_pair.h) and times one expert's forward on this GPU (gate, up, SwiGLU, down; the 128-wide rotation
// rotations with the expert's fp16 suh / svh vectors).
//
// usage: stq_pair_bench model.basalt [layer] [expert] [iters]
//          [--x FILE]          input activation, raw little-endian float32 [n_embd]
//          [--dump FILE]       raw float32 GPU output [n_embd]
//          [--dump-ref FILE]   raw float64 CPU reference output [n_embd]
//          [--no-cpu]          skip the CPU reference
//          [--gemv-only]       time and check the gate's PAIR1 GEMV alone
// env: STQ_KERNEL_FILE (default zero/kernels/stq_pair.cl)
#include "../src/clrt.h"
#include "../src/basalt.h"
#include "../src/stq_pair.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static bool read_raw(const std::string& path, void* dst, size_t bytes) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.read((char*)dst, (std::streamsize)bytes);
  return (size_t)f.gcount() == bytes;
}

static bool write_raw(const std::string& path, const void* src, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f.write((const char*)src, (std::streamsize)bytes);
  return (bool)f;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    fprintf(stderr, "usage: stq_pair_bench model.basalt [layer] [expert] [iters] [--x FILE] [--dump FILE] "
                    "[--dump-ref FILE] [--no-cpu] [--gemv-only]\n");
    return 1;
  }
  const std::string model = argv[1];
  int layer = 0, expert = 0, iters = 8;
  std::string xfile, dumpfile, reffile;
  bool no_cpu = false, gemv_only = false;
  int npos = 0;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--x" && i + 1 < argc) xfile = argv[++i];
    else if (a == "--dump" && i + 1 < argc) dumpfile = argv[++i];
    else if (a == "--dump-ref" && i + 1 < argc) reffile = argv[++i];
    else if (a == "--no-cpu") no_cpu = true;
    else if (a == "--gemv-only") gemv_only = true;
    else if (npos == 0) { layer = atoi(argv[i]); ++npos; }
    else if (npos == 1) { expert = atoi(argv[i]); ++npos; }
    else if (npos == 2) { iters = std::max(1, atoi(argv[i])); ++npos; }
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  try {
    BasaltFile b;
    b.open(model);
    printf("basalt: %s, version %u, %llu bytes, %llu sections; layer %d expert %d\n", b.meta["name"].as_string().c_str(),
           b.version, (unsigned long long)b.file_bytes, (unsigned long long)b.section_list.size(), layer, expert);
    const BasaltLayerLayout& L = b.layer(layer);
    const BasaltExpertLayout& E = b.expert(layer, expert);
    const int ne = (int)b.n_embd, nf = (int)b.n_ff;
    const stq::ExpertRef f = stq::expert_ref_layout(ne, nf, E.gu_type, E.up_type, E.d_type);
    if (E.bytes != f.total)
      throw std::runtime_error("expert blob is " + std::to_string(E.bytes) + " B, expected " + std::to_string(f.total));
    printf("expert: gu_type %d (n=%d), up_type %d (n=%d), d_type %d (n=%d); %zu bytes; layer slot %llu\n", E.gu_type,
           stq::pair_n(E.gu_type), E.up_type, stq::pair_n(E.up_type), E.d_type, stq::pair_n(E.d_type), (size_t)E.bytes,
           (unsigned long long)L.slot_bytes);
    std::vector<uint8_t> blob;
    const size_t got = b.read_expert(layer, expert, blob);
    if (got != (size_t)E.bytes) throw std::runtime_error("short expert read");

    std::vector<float> x((size_t)ne);
    if (!xfile.empty()) {
      if (!read_raw(xfile, x.data(), x.size() * 4)) throw std::runtime_error("cannot read --x file " + xfile);
    } else {
      for (int i = 0; i < ne; ++i) x[(size_t)i] = std::sin((float)i * 0.37f) * (1.0f + 0.1f * (float)(i % 7));
    }

    std::vector<double> y_ref((size_t)ne, 0.0);
    if (!no_cpu) {
      const auto t0 = std::chrono::steady_clock::now();
      stq::expert_forward_f64(f, blob.data(), x.data(), y_ref.data(), 10.0f);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      printf("cpu reference: %.1f ms, y[0..4] = %.6f %.6f %.6f %.6f %.6f\n", ms, y_ref[0], y_ref[1], y_ref[2], y_ref[3],
             y_ref[4]);
      if (!reffile.empty() && !write_raw(reffile, y_ref.data(), y_ref.size() * 8))
        fprintf(stderr, "warning: cannot write %s\n", reffile.c_str());
    }

    ClRt cl;
    if (!cl.init()) return 1;
    const char* kf = getenv("STQ_KERNEL_FILE");
    const std::string src = read_file(kf ? kf : "zero/kernels/stq_pair.cl");
    cl_program prog = cl.build(src, "-cl-std=CL3.0 -cl-mad-enable");
    cl_kernel k_rot = cl.kernel(prog, "stq_rot128");
    cl_kernel k_gemv = cl.kernel(prog, "stq_pair_gemv");
    cl_kernel k_swiglu = cl.kernel(prog, "stq_swiglu");
    auto kstats = [&](const char* nm, cl_kernel k) {
      size_t wg = 0, lm = 0, pm = 0;
      cl_ulong priv = 0;
      clGetKernelWorkGroupInfo(k, cl.device, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, nullptr);
      clGetKernelWorkGroupInfo(k, cl.device, (cl_kernel_work_group_info)0x11B2, sizeof lm, &lm, nullptr);
      clGetKernelWorkGroupInfo(k, cl.device, (cl_kernel_work_group_info)0x11B3, sizeof pm, &pm, nullptr);
      clGetKernelWorkGroupInfo(k, cl.device, (cl_kernel_work_group_info)0x11B4, sizeof priv, &priv, nullptr);
      printf("%s: max work-group %zu, local %zu B, preferred multiple %zu, private %llu B\n", nm, wg, lm, pm,
             (unsigned long long)priv);
    };
    kstats("stq_rot128", k_rot);
    kstats("stq_pair_gemv", k_gemv);
    kstats("stq_swiglu", k_swiglu);

    // weights: three trellises and the tail of six fp16 vectors; each trellis is uploaded as its own buffer
    const size_t gate_bytes = f.up_off, down_bytes = f.vec_off - f.down_off;
    cl_mem d_gate = cl.buffer(CL_MEM_READ_ONLY, gate_bytes, blob.data() + f.gate_off);
    cl_mem d_up = cl.buffer(CL_MEM_READ_ONLY, f.up_off - f.gate_off, blob.data() + f.up_off);
    cl_mem d_down = cl.buffer(CL_MEM_READ_ONLY, down_bytes, blob.data() + f.down_off);
    cl_mem d_vec = cl.buffer(CL_MEM_READ_ONLY, 6 * (size_t)(ne + nf), blob.data() + f.vec_off);  // 6 fp16 vectors: 6*(ne+nf) bytes

    cl_mem d_x = cl.buffer(CL_MEM_READ_ONLY, x.size() * 4, x.data());
    cl_mem d_xg = cl.buffer(CL_MEM_READ_WRITE, (size_t)ne * 4);
    cl_mem d_xu = cl.buffer(CL_MEM_READ_WRITE, (size_t)ne * 4);
    cl_mem d_zg = cl.buffer(CL_MEM_READ_WRITE, (size_t)nf * 4);
    cl_mem d_zu = cl.buffer(CL_MEM_READ_WRITE, (size_t)nf * 4);
    cl_mem d_g = cl.buffer(CL_MEM_READ_WRITE, (size_t)nf * 4);
    cl_mem d_u = cl.buffer(CL_MEM_READ_WRITE, (size_t)nf * 4);
    cl_mem d_h = cl.buffer(CL_MEM_READ_WRITE, (size_t)nf * 4);
    cl_mem d_xd = cl.buffer(CL_MEM_READ_WRITE, (size_t)nf * 4);
    cl_mem d_zd = cl.buffer(CL_MEM_READ_WRITE, (size_t)ne * 4);
    cl_mem d_y = cl.buffer(CL_MEM_READ_WRITE, (size_t)ne * 4);

    auto rot = [&](cl_mem in, int scale_off, int n, int mode, cl_mem out, cl_event* ev) {
      set_args(k_rot, 0, in, d_vec, 0, scale_off, n, mode, out);
      size_t gws = (size_t)n, lws = 128;
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k_rot, 1, nullptr, &gws, &lws, 0, nullptr, ev));
    };
    auto gemv = [&](cl_mem w, int type, int nin, int nout, cl_mem xr, cl_mem z, cl_event* ev) {
      const int n = stq::pair_n(type);
      const stq::PairRow& p = stq::pair_row(n);
      const cl_uint cw_mask = stq::pair_window(type) == 18 ? 0x3ffffu : 0xffffu;
      set_args(k_gemv, 0, w, 0, n, nin, nout, (cl_uint)p.mult, (cl_uint)p.rot, (cl_uint)p.mask0, (cl_uint)p.mask1,
               cw_mask, xr, z);
      size_t lws = 32, gws = (size_t)nout;
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k_gemv, 1, nullptr, &gws, &lws, 0, nullptr, ev));
    };
    auto swiglu = [&](cl_mem g, cl_mem u, int n, float limit, cl_mem out, cl_event* ev) {
      set_args(k_swiglu, 0, g, u, n, limit, out);
      size_t lws = 256, gws = (size_t)((n + 255) / 256 * 256);
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k_swiglu, 1, nullptr, &gws, &lws, 0, nullptr, ev));
    };
    auto expert_forward = [&](cl_event* evs, int nev) {
      int e = 0;
      rot(d_x, f.suh_g, ne, 0, d_xg, nev > e ? &evs[e] : nullptr); ++e;
      gemv(d_gate, E.gu_type, ne, nf, d_xg, d_zg, nev > e ? &evs[e] : nullptr); ++e;
      rot(d_zg, f.svh_g, nf, 1, d_g, nev > e ? &evs[e] : nullptr); ++e;
      rot(d_x, f.suh_u, ne, 0, d_xu, nev > e ? &evs[e] : nullptr); ++e;
      gemv(d_up, E.up_type, ne, nf, d_xu, d_zu, nev > e ? &evs[e] : nullptr); ++e;
      rot(d_zu, f.svh_u, nf, 1, d_u, nev > e ? &evs[e] : nullptr); ++e;
      swiglu(d_g, d_u, nf, 10.0f, d_h, nev > e ? &evs[e] : nullptr); ++e;
      rot(d_h, f.suh_d, nf, 0, d_xd, nev > e ? &evs[e] : nullptr); ++e;
      gemv(d_down, E.d_type, nf, ne, d_xd, d_zd, nev > e ? &evs[e] : nullptr); ++e;
      rot(d_zd, f.svh_d, ne, 1, d_y, nev > e ? &evs[e] : nullptr); ++e;
    };

    if (gemv_only) {
      // check and time the gate's PAIR1 GEMV alone: monitor = rot(x), GEMV, and (if wanted) rot(z)
      rot(d_x, f.suh_g, ne, 0, d_xg, nullptr);
      gemv(d_gate, E.gu_type, ne, nf, d_xg, d_zg, nullptr);
      clFinish(cl.queue);
      std::vector<float> zg((size_t)nf);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, d_zg, CL_TRUE, 0, zg.size() * 4, zg.data(), 0, nullptr, nullptr));
      if (!no_cpu) {
        std::vector<double> xg((size_t)ne), zref((size_t)nf);
        std::vector<uint16_t> v((size_t)3 * (ne + nf));
        std::memcpy(v.data(), blob.data() + f.vec_off, v.size() * 2);
        stq::rot_scale_f64(x.data(), v.data() + f.suh_g, ne, xg.data());
        stq::gemv_inner_f64(E.gu_type, blob.data() + f.gate_off, ne, nf, xg.data(), zref.data());
        double maxd = 0, maxr = 0;
        for (int i = 0; i < nf; ++i) {
          const double dd = std::fabs((double)zg[(size_t)i] - zref[(size_t)i]);
          maxd = std::max(maxd, dd);
          maxr = std::max(maxr, std::fabs(zref[(size_t)i]));
        }
        printf("gate GEMV: %d x %d, max |err| %.3g (max |ref| %.3g, rel %.2e)\n", nf, ne, maxd, maxr,
               maxd / std::max(maxr, 1e-30));
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) gemv(d_gate, E.gu_type, ne, nf, d_xg, d_zg, nullptr);
      clFinish(cl.queue);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      printf("gate GEMV: %.3f ms, %.1f GB/s (%.2f MB)\n", ms, gate_bytes / 1e6 / (ms / 1e3), gate_bytes / 1e6);
      return 0;
    }

    // correctness: one pass with per-kernel events
    cl_event evs[10];
    expert_forward(evs, 10);
    clFinish(cl.queue);
    double ev_ms[10] = {};
    for (int i = 0; i < 10; ++i) {
      ev_ms[i] = ClRt::event_ms(evs[i]);
      clReleaseEvent(evs[i]);
    }
    std::vector<float> y((size_t)ne);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, d_y, CL_TRUE, 0, y.size() * 4, y.data(), 0, nullptr, nullptr));
    printf("gpu y[0..4] = %.6f %.6f %.6f %.6f %.6f\n", y[0], y[1], y[2], y[3], y[4]);
    printf("kernel ms: rot_g %.3f gemv_g %.3f rotg %.3f rot_u %.3f gemv_u %.3f rotu %.3f swiglu %.3f rot_d %.3f "
           "gemv_d %.3f rot_d_out %.3f (sum %.3f)\n",
           ev_ms[0], ev_ms[1], ev_ms[2], ev_ms[3], ev_ms[4], ev_ms[5], ev_ms[6], ev_ms[7], ev_ms[8], ev_ms[9],
           ev_ms[0] + ev_ms[1] + ev_ms[2] + ev_ms[3] + ev_ms[4] + ev_ms[5] + ev_ms[6] + ev_ms[7] + ev_ms[8] + ev_ms[9]);
    if (!no_cpu) {
      double maxd = 0, maxr = 0, rms_d = 0, rms_r = 0;
      for (int i = 0; i < ne; ++i) {
        const double dd = (double)y[(size_t)i] - y_ref[(size_t)i];
        maxd = std::max(maxd, std::fabs(dd));
        maxr = std::max(maxr, std::fabs(y_ref[(size_t)i]));
        rms_d += dd * dd;
        rms_r += y_ref[(size_t)i] * y_ref[(size_t)i];
      }
      printf("expert output: max |err| %.3g (max |ref| %.3g), rms rel %.2e\n", maxd, maxr,
             std::sqrt(rms_d / std::max(rms_r, 1e-30)));
    }
    if (!dumpfile.empty() && !write_raw(dumpfile, y.data(), y.size() * 4))
      fprintf(stderr, "warning: cannot write %s\n", dumpfile.c_str());

    // throughput: iters full expert forwards, wall time per forward
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) expert_forward(nullptr, 0);
    clFinish(cl.queue);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    printf("expert forward: %.3f ms (%zu bytes, %.1f GB/s effective; %.0f experts/s; 240 experts ~ %.1f ms/token)\n", ms,
           (size_t)E.bytes, E.bytes / 1e6 / (ms / 1e3), 1000.0 / ms, 240.0 * ms);
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "stq_pair_bench: %s\n", e.what());
    return 1;
  }
}
