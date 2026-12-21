// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>

namespace elastic_local_planner {
// Wire contract: faster_slam/doc/localization_health.md. level/message never
// determine permission to move. Optional keys are retained without interpreting.
struct HealthReport {
    unsigned mode = 0;
    uint64_t sequence = 0, state_id = 0;
    std::string source, reason;
    double stamp = 0.0;

};

enum class HealthReceipt { ACCEPTED, IGNORED, INVALID };
class HealthReceiver {
public:
    HealthReport report;
    std::string error;
    bool restarted = false;

    HealthReceipt observe(const diagnostic_msgs::msg::DiagnosticArray &message,
                          double now, double timeout) {
        restarted = false;
        auto invalid = [this](const std::string &why) {
            error = why;
            return HealthReceipt::INVALID;
        };
        const diagnostic_msgs::msg::DiagnosticStatus *main = nullptr;
        for (const auto &status : message.status) {
            if (status.name != "localization/navigation_health") continue;
            if (main) return invalid("duplicate_main_status");
            main = &status;
        }
        if (!main) return invalid("missing_main_status");
        std::map<std::string, std::string> values;
        for (const auto &kv : main->values)
            if (!values.emplace(kv.key, kv.value).second) return invalid("duplicate_key:" + kv.key);
        for (const auto *key : {"schema_version", "mode", "reason", "source_instance", "sequence", "state_id"})
            if (!values.count(key) || values[key].empty()) return invalid(std::string("missing_field:") + key);
        if (values["schema_version"] != "1") return invalid("unsupported_schema");
        HealthReport next;
        uint64_t mode;
        if (!number(values["mode"], mode) || mode > 3) return invalid("invalid_mode");
        if (!number(values["sequence"], next.sequence) || !next.sequence ||
            !number(values["state_id"], next.state_id)) return invalid("invalid_sequence_or_state_id");
        next.mode = static_cast<unsigned>(mode);
        next.source = values["source_instance"];
        next.reason = values["reason"];
        next.stamp = static_cast<double>(message.header.stamp.sec) + message.header.stamp.nanosec * 1e-9;
        if (message.header.stamp.nanosec >= 1000000000 || next.stamp <= 0.0 ||
            !std::isfinite(now) || now - next.stamp > timeout || now - next.stamp < -0.05)
            return invalid("health_publication_time_invalid");
        if (retired_.count(next.source) || (next.source == report.source && next.sequence <= report.sequence))
            return HealthReceipt::IGNORED;  // Do not refresh the heartbeat on replay.
        restarted = !report.source.empty() && next.source != report.source;
        if (restarted) retired_.insert(report.source);
        report = std::move(next);
        error.clear();
        return HealthReceipt::ACCEPTED;
    }
private:
    static bool number(const std::string &s, uint64_t &n) {
        const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
        return result.ec == std::errc() && result.ptr == s.data() + s.size();
    }
    std::set<std::string> retired_;
};
}  // namespace elastic_local_planner
