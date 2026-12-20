// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>

namespace bspline_local_planner
{

struct DynamicSafetyGate
{
    bool enabled = false;
    bool fail_closed = false;
    double timeout = 0.5;
    bool stop_requested = false;
    bool has_received = false;
    double last_receive_time = -1e10;

    void observe(bool stop, double now)
    {
        if (!std::isfinite(now))
            return;
        stop_requested = stop;
        last_receive_time = now;
        has_received = true;
    }

    bool fresh(double now) const
    {
        if (!has_received || !std::isfinite(now) || !std::isfinite(timeout) || timeout <= 0.0)
            return false;
        const double age = now - last_receive_time;
        return age >= -0.05 && age <= timeout;
    }

    bool shouldStop(double now) const
    {
        if (!enabled)
            return false;
        if (!fresh(now))
            return fail_closed;
        return stop_requested;
    }

};

}  // namespace bspline_local_planner
