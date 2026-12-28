// Inkling 2's one-token short convolution of one channel (2026-12-14): a part with no kernels, in front of
// ops_inkling.cl (ink_conv1, ink_conv1x2) and of decode.cl (the GEMV's -DINK_CONV epilogue, the attention output's
// conv), so both compile the same function: the same values bit for bit (zero/clrt.h KernelParts)
#ifndef INK_CONV_H_CL
#define INK_CONV_H_CL
// (channel c's conv of its one input xc; returns the output and moves the state on)
inline float ink_conv1_c(float xc, __global const float* w, __global const float* dyn, int has_dyn, int nh,
                         __global float* state, int c, int C, int NC, float scale) {
  __global float* s = state + (size_t)c * (NC - 1);
#define INK_X1(tt) ((tt) >= 0 ? xc : s[(NC - 1) + (tt)])
  float acc = 0.0f;
  for (int k = 0; k < NC; ++k) acc += w[(size_t)c * NC + k] * INK_X1(-(NC - 1) + k);
  if (has_dyn) {
    __global const float* dt = dyn + (size_t)(c / (C / nh)) * NC;
    for (int lag = 0; lag < NC; ++lag) acc += INK_X1(-lag) * dt[lag];
  }
  const float o = (xc + acc) * scale;
#undef INK_X1
  for (int k = 0; k < NC - 1; ++k) s[k] = k == NC - 2 ? xc : s[k + 1];
  return o;
}
#endif
