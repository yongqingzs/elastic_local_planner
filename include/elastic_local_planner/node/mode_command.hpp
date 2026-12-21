// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/srv/set_parameters_atomically.hpp>
#include <nlohmann/json.hpp>
#include <std_msgs/msg/string.hpp>
#include <set>

namespace elastic_local_planner::mode_command {
inline bool parse(const std::vector<rcl_interfaces::msg::Parameter>& parameters,
                  const std::string& key, const std::set<std::string>& allowed,
                  std::string& value, std::string& id, std::string& error) {
    std::set<std::string> keys;
    for (const auto& p : parameters) {
        if (!keys.insert(p.name).second || p.value.type != rcl_interfaces::msg::ParameterType::PARAMETER_STRING) {
            error = "duplicate parameter or invalid type"; return false;
        }
        if (p.name == key) value = p.value.string_value;
        else if (p.name == "command_id") id = p.value.string_value;
        else { error = "unknown command parameter: " + p.name; return false; }
    }
    if (keys.size() != 2 || id.empty() || !allowed.count(value)) {
        error = "require " + key + " (supported string) and command_id (nonempty string)"; return false;
    }
    return true;
}
inline void publish(const rclcpp::Publisher<std_msgs::msg::String>::SharedPtr& publisher,
                    const std::string& key, const std::string& value, const std::string& id = "") {
    std_msgs::msg::String message;
    message.data = nlohmann::json{{"schema_version", 1}, {"command_id", id}, {key, value}}.dump();
    publisher->publish(message);
}
}
