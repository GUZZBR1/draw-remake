#include "core/homography.hpp"

#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <vector>

namespace drawremake {
namespace {

std::vector<cv::Point2f> toOpenCv(const Quad& points) {
    std::vector<cv::Point2f> result;
    result.reserve(points.size());
    for (const auto& point : points) {
        result.emplace_back(point.x, point.y);
    }
    return result;
}

double squaredDistance(const Point2f& a, const Point2f& b) {
    const double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
    const double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
    return dx * dx + dy * dy;
}

double polygonArea(const Quad& points) {
    double twice_area = 0.0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& a = points[i];
        const auto& b = points[(i + 1) % points.size()];
        twice_area += static_cast<double>(a.x) * static_cast<double>(b.y) -
                      static_cast<double>(a.y) * static_cast<double>(b.x);
    }
    return std::abs(twice_area) * 0.5;
}

bool hasDegenerateGeometry(const Quad& points) {
    constexpr double min_squared_distance = 1e-8;
    constexpr double min_area = 1.0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (std::size_t j = i + 1; j < points.size(); ++j) {
            if (squaredDistance(points[i], points[j]) < min_squared_distance) {
                return true;
            }
        }
    }
    return polygonArea(points) < min_area;
}

bool isFinite(const std::array<double, 9>& matrix) {
    for (const double value : matrix) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::optional<Homography> Homography::fromPointCorrespondences(const Quad& source, const Quad& destination) {
    if (hasDegenerateGeometry(source) || hasDegenerateGeometry(destination)) {
        return std::nullopt;
    }

    const cv::Mat cv_homography = cv::findHomography(toOpenCv(source), toOpenCv(destination), 0);
    if (cv_homography.empty() || cv_homography.rows != 3 || cv_homography.cols != 3) {
        return std::nullopt;
    }

    std::array<double, 9> matrix{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            matrix[static_cast<std::size_t>(row * 3 + col)] = cv_homography.at<double>(row, col);
        }
    }

    if (!isFinite(matrix)) {
        return std::nullopt;
    }
    return Homography(matrix);
}

Point2f Homography::apply(const Point2f& point) const {
    const double x = static_cast<double>(point.x);
    const double y = static_cast<double>(point.y);
    const double denominator = matrix_[6] * x + matrix_[7] * y + matrix_[8];
    if (std::abs(denominator) < std::numeric_limits<double>::epsilon()) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        return {nan, nan};
    }
    return {static_cast<float>((matrix_[0] * x + matrix_[1] * y + matrix_[2]) / denominator),
            static_cast<float>((matrix_[3] * x + matrix_[4] * y + matrix_[5]) / denominator)};
}

std::optional<Homography> Homography::inverted() const {
    cv::Mat forward(3, 3, CV_64F);
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            forward.at<double>(row, col) = matrix_[static_cast<std::size_t>(row * 3 + col)];
        }
    }

    cv::Mat inverse;
    const double determinant = cv::invert(forward, inverse, cv::DECOMP_LU);
    if (std::abs(determinant) < std::numeric_limits<double>::epsilon() || inverse.empty()) {
        return std::nullopt;
    }

    std::array<double, 9> matrix{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            matrix[static_cast<std::size_t>(row * 3 + col)] = inverse.at<double>(row, col);
        }
    }
    if (!isFinite(matrix)) {
        return std::nullopt;
    }
    return Homography(matrix);
}

}  // namespace drawremake
