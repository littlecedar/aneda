// --small-ctx (model/config.h small_slot_ctx): 0 is max_ctx / kUnitMul, an explicit value is the small
// slots' positions, and 0..max_ctx is the accepted range (-1, which the parser and Model::Impl reject).
// Host only, no GPU (the CMake target small_ctx_test).
#include <cstdio>

#include "model/config.h"

using namespace model;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
  if (ok) return;
  ++fails;
  std::printf("FAIL: %s\n", what);
}

}  // namespace

int main() {
  constexpr int kCtx1M = 1 << 20;  // 1,048,576 positions: kUnitMul units of 131,072
  check(small_slot_ctx(0, kCtx1M) == kCtx1M / kUnitMul, "0 is max_ctx / kUnitMul (131,072)");
  check(small_slot_ctx(0, 65536) == 65536 / kUnitMul, "0 at Options' default max_ctx is 8,192");
  check(small_slot_ctx(262144, kCtx1M) == 262144, "an explicit 262,144 stays 262,144");
  check(small_slot_ctx(1, kCtx1M) == 1, "1 position is in range");
  check(small_slot_ctx(kCtx1M, kCtx1M) == kCtx1M, "max_ctx itself is in range");
  check(small_slot_ctx(kCtx1M + 1, kCtx1M) < 0, "above max_ctx is rejected");
  check(small_slot_ctx(-1, kCtx1M) < 0, "below 0 is rejected");
  if (fails) {
    std::printf("small_ctx_test: %d FAILED\n", fails);
    return 1;
  }
  std::printf("small_ctx_test: ok\n");
  return 0;
}
