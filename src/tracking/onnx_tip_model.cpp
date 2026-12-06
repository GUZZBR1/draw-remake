#include "tracking/onnx_tip_model.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace drawremake {
namespace {

// Must match tools/train/dataset.py.
constexpr int kStride = 4;
constexpr int kDownscale = 2;

}  // namespace

struct OnnxTipModel::Impl {
    Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "drawremake"};
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    cv::Mat half;
    std::vector<float> input;
};

OnnxTipModel::OnnxTipModel(const std::string& path, const int threads) : impl_(std::make_unique<Impl>()) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    impl_->session = std::make_unique<Ort::Session>(impl_->environment, path.c_str(), options);
}

OnnxTipModel::~OnnxTipModel() = default;

std::optional<TipPeak> OnnxTipModel::locate(const FramePacket& frame, const TipRegion& region) {
    if (!frame.isValid() || frame.format == PixelFormat::Gray8) {
        return std::nullopt;
    }
    // Model dimensions are multiples of 8 half-resolution pixels.
    const int width = (region.width / kDownscale / 8) * 8;
    const int height = (region.height / kDownscale / 8) * 8;
    if (width < 32 || height < 32 || region.x < 0 || region.y < 0 || region.x + region.width > frame.width ||
        region.y + region.height > frame.height) {
        return std::nullopt;
    }
    const cv::Mat view(frame.height, frame.width, CV_8UC3, const_cast<std::byte*>(frame.data()),
                       static_cast<std::size_t>(frame.stride_bytes));
    cv::resize(view(cv::Rect(region.x, region.y, width * kDownscale, height * kDownscale)), impl_->half,
               cv::Size(width, height), 0.0, 0.0, cv::INTER_AREA);

    const auto plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    impl_->input.resize(3 * plane);
    const bool rgb = frame.format == PixelFormat::Rgb8;
    for (int y = 0; y < height; ++y) {
        const auto* row = impl_->half.ptr<unsigned char>(y);
        for (int x = 0; x < width; ++x) {
            const auto index = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
            for (int channel = 0; channel < 3; ++channel) {
                const int source = rgb ? 2 - channel : channel;
                impl_->input[static_cast<std::size_t>(channel) * plane + index] =
                    static_cast<float>(row[x * 3 + source]) / 255.0F;
            }
        }
    }

    const std::array<std::int64_t, 4> shape{1, 3, height, width};
    const auto tensor = Ort::Value::CreateTensor<float>(impl_->memory, impl_->input.data(), impl_->input.size(),
                                                        shape.data(), shape.size());
    const char* input_names[] = {"image"};
    const bool has_contact = impl_->session->GetOutputCount() >= 3;
    const char* output_names[] = {"heat", "offset", "contact"};
    const auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, has_contact ? 3 : 2);

    const int columns = width / kStride;
    const int rows = height / kStride;
    const auto cells = static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
    const float* heat = outputs[0].GetTensorData<float>();
    const float* offset = outputs[1].GetTensorData<float>();
    const auto best = static_cast<std::size_t>(std::max_element(heat, heat + cells) - heat);
    const auto column = static_cast<float>(best % static_cast<std::size_t>(columns));
    const auto row = static_cast<float>(best / static_cast<std::size_t>(columns));
    constexpr float kToImage = static_cast<float>(kStride * kDownscale);
    std::optional<float> contact_prob;
    if (has_contact) {
        contact_prob = outputs[2].GetTensorData<float>()[best];
    }
    return TipPeak{{static_cast<float>(region.x) + (column + offset[best]) * kToImage,
                    static_cast<float>(region.y) + (row + offset[cells + best]) * kToImage},
                   heat[best],
                   contact_prob};
}

}  // namespace drawremake
