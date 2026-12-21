// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <functional>
#include <utility>

namespace elastic_local_planner
{

using XYCell = std::pair<double, double>;

inline XYCell xyCell(double x, double y, double size)
{
  return {std::floor(x / size), std::floor(y / size)};
}

struct XYCellHash
{
  std::size_t operator()(const XYCell &cell) const
  {
    const std::hash<double> hash;
    const std::size_t x = hash(cell.first);
    return x ^ (hash(cell.second) + 0x9e3779b9u + (x << 6) + (x >> 2));
  }
};

}  // namespace elastic_local_planner
