#pragma once

#include <algorithm>
#include <cmath>

#include "core/geometry.hpp"

namespace drawremake {

class OneEuroFilter {
public:
    OneEuroFilter(float min_cutoff_hz = 1.0F, float beta = 0.007F, float derivative_cutoff_hz = 1.0F)
        : min_cutoff_hz_(min_cutoff_hz), beta_(beta), derivative_cutoff_hz_(derivative_cutoff_hz) {}

    void reset() {
        initialized_ = false;
        x_previous_ = 0.0F;
        derivative_previous_ = 0.0F;
    }

    [[nodiscard]] float filter(float value, double dt_seconds) {
        if (!initialized_) {
            initialized_ = true;
            x_previous_ = value;
            derivative_previous_ = 0.0F;
            return value;
        }
        if (dt_seconds <= 1.0e-6) {
            return x_previous_;
        }

        const float derivative = (value - x_previous_) / static_cast<float>(dt_seconds);
        const float derivative_alpha = alpha(derivative_cutoff_hz_, dt_seconds);
        const float derivative_hat = derivative_alpha * derivative + (1.0F - derivative_alpha) * derivative_previous_;
        const float cutoff = min_cutoff_hz_ + beta_ * std::abs(derivative_hat);
        const float value_alpha = alpha(cutoff, dt_seconds);
        const float filtered = x_previous_ + value_alpha * (value - x_previous_);

        x_previous_ = filtered;
        derivative_previous_ = derivative_hat;
        return filtered;
    }

private:
    [[nodiscard]] static float alpha(float cutoff_hz, double dt_seconds) {
        const float tau = 1.0F / (2.0F * 3.14159265358979323846F * std::max(1.0e-4F, cutoff_hz));
        return 1.0F / (1.0F + tau / static_cast<float>(dt_seconds));
    }

    float min_cutoff_hz_;
    float beta_;
    float derivative_cutoff_hz_;
    bool initialized_ = false;
    float x_previous_ = 0.0F;
    float derivative_previous_ = 0.0F;
};

class OneEuroPointFilter {
public:
    OneEuroPointFilter(float min_cutoff_hz = 1.0F, float beta = 0.007F, float derivative_cutoff_hz = 1.0F)
        : x_filter_(min_cutoff_hz, beta, derivative_cutoff_hz),
          y_filter_(min_cutoff_hz, beta, derivative_cutoff_hz) {}

    void reset() {
        x_filter_.reset();
        y_filter_.reset();
    }

    [[nodiscard]] Point2f filter(const Point2f& point, double dt_seconds) {
        return {x_filter_.filter(point.x, dt_seconds), y_filter_.filter(point.y, dt_seconds)};
    }

private:
    OneEuroFilter x_filter_;
    OneEuroFilter y_filter_;
};

}  // namespace drawremake
