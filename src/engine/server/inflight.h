// The stats line's in-flight gauge (serve.cpp stats_tick): a request admitted or finished adds the count
// it held times the time since the last event, so the tick reports the interval's mean requests in
// flight — never the interval's peak or its served total.
#pragma once

namespace srv {

struct InflightGauge {
  double busy = 0;     // request-seconds in flight over the interval
  double t = 0;        // the last event's time
  int now = 0;         // requests in flight now
  bool started = false;  // an event or restart has set t

  void event(double when, int delta) {
    if (started) busy += double(now) * (when - t);
    t = when, started = true;
    now += delta;
  }
  // Closes the integral at `until`, returns the mean over [since, until) and starts the next interval.
  double mean(double since, double until) {
    event(until, 0);
    const double m = until > since ? busy / (until - since) : 0.0;
    busy = 0;
    return m;
  }
  // The clock starts at `when`: the count seen so far stays (those requests are still in flight), and
  // nothing before it belongs to an interval.
  void restart(double when) {
    busy = 0;
    t = when, started = true;
  }
};

}  // namespace srv
