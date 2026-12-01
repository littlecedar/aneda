// The stats line's in-flight gauge, no device: idle 0, one continuous request 1.0, overlap fractional,
// and the interval boundary closing the integral and starting the next interval there.
// Build: g++ -std=c++17 -I engine engine/server/tests/inflight_test.cpp -o inflight_test
#include <cmath>
#include <cstdio>

#include "server/inflight.h"

static int fails = 0;
static void check(double got, double want, const char* what) {
  if (!(std::fabs(got - want) <= 1e-9))
    std::fprintf(stderr, "inflight_test: %s: got %.6f want %.6f\n", what, got, want), ++fails;
}

int main() {
  {
    srv::InflightGauge g;
    g.restart(0);
    check(g.mean(0, 10), 0.0, "an idle interval is 0");
  }
  {
    srv::InflightGauge g;
    g.restart(0);
    g.event(0, +1);
    check(g.mean(0, 10), 1.0, "one request over the whole interval is 1");
  }
  {
    srv::InflightGauge g;
    g.restart(0);
    g.event(0, +1);
    g.event(0, +1);
    check(g.mean(0, 10), 2.0, "two concurrent requests are 2");
  }
  {
    // one for the whole interval and a second admitted at 4 s: 4 s at 1 + 6 s at 2 = 16 request-seconds
    srv::InflightGauge g;
    g.restart(0);
    g.event(0, +1);
    g.event(4, +1);
    check(g.mean(0, 10), 1.6, "an overlap is fractional, never the peak");
  }
  {
    // the boundary closes [0,10) at 10 and starts [10,20) there; a finish at 15 leaves half the interval
    srv::InflightGauge g;
    g.restart(0);
    g.event(0, +1);
    check(g.mean(0, 10), 1.0, "the first interval");
    g.event(15, -1);
    check(g.mean(10, 20), 0.5, "the finishing interval is partial");
    check(g.mean(20, 30), 0.0, "and the next interval is idle");
  }
  if (fails) return 1;
  return 0;
}
