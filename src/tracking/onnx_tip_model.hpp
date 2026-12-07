#pragma once

#include <memory>
#include <string>

#include "tracking/model_pen_tracker.hpp"

namespace drawremake {

// CPU ONNX Runtime backend for the heatmap model exported by tools/train.
class OnnxTipModel : public TipModel {
public:
    explicit OnnxTipModel(const std::string& path, int threads = 2);
    ~OnnxTipModel() override;

    [[nodiscard]] std::optional<TipPeak> locate(const FramePacket& frame, const TipRegion& region) override;
    void reset() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace drawremake
