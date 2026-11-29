// Error checks shared by every part of the engine.
#pragma once
#include <cstdarg>
#include <cstdlib>
#include <cuda_runtime.h>

#include "common/log.h"

[[noreturn]] inline void die(const char* fmt, ...) {
  char text[4000];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(text, sizeof text, fmt, ap);
  va_end(ap);
  lg::msg_at(lg::rank_ref(), lg::kFatal, "fatal", text);
  std::abort();
}

#define CUDA_CHECK(x)                                                                     \
  do {                                                                                    \
    cudaError_t e_ = (x);                                                                 \
    if (e_ != cudaSuccess) die("%s:%d: %s: %s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
  } while (0)
