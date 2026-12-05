#pragma once

#include <array>
#include <optional>

#include "core/geometry.hpp"

namespace drawremake {

class Homography {
public:
    static std::optional<Homography> fromPointCorrespondences(const Quad& source, const Quad& destination);

    [[nodiscard]] Point2f apply(const Point2f& point) const;
    [[nodiscard]] std::optional<Homography> inverted() const;
    [[nodiscard]] const std::array<double, 9>& matrix() const { return matrix_; }

private:
    explicit Homography(std::array<double, 9> matrix) : matrix_(matrix) {}

    std::array<double, 9> matrix_{};
};

}  // namespace drawremake
