#pragma once

#include <format>
#include <sstream>
#include <type_traits>
#include <Eigen/Dense>

// std::formatter specialization for all Eigen dense types (Matrix, Array,
// Vector, and expressions such as Transpose, Block, rowwise().sum(), etc.).
//
// Enables direct use with std::print / std::println / std::format:
//
//   Eigen::MatrixXd A = ...;
//   std::println("{}", A);
//   std::println("{}", v.transpose());
//   std::string s = std::format("result = {}", A * b);
//
// Output matches Eigen's default operator<< format.

template<typename T>
    requires std::is_base_of_v<Eigen::DenseBase<T>, T>
struct std::formatter<T> : std::formatter<std::string>
{
    auto format(const T& m, std::format_context& ctx) const
    {
        std::ostringstream oss;
        oss << m;
        return std::formatter<std::string>::format(oss.str(), ctx);
    }
};
