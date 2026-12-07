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
constexpr int kRoiNativeSize = 128;

}  // namespace

struct OnnxTipModel::Impl {
    Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "drawremake"};
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    cv::Mat half;
    cv::Mat prev_frame;
    std::vector<float> input;
    bool roi_softmax_mode = false;
    int input_channels = 3;
};

OnnxTipModel::OnnxTipModel(const std::string& path, const int threads) : impl_(std::make_unique<Impl>()) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    impl_->session = std::make_unique<Ort::Session>(impl_->environment, path.c_str(), options);
    if (impl_->session->GetInputCount() >= 1) {
        const auto shape = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() >= 2 && shape[1] == 6) {
            impl_->input_channels = 6;
        }
    }
    if (impl_->session->GetOutputCount() >= 2) {
        Ort::AllocatorWithDefaultOptions alloc;
        const auto name0 = impl_->session->GetOutputNameAllocated(0, alloc);
        impl_->roi_softmax_mode = (std::string(name0.get()) == "xy");
    }
}

OnnxTipModel::~OnnxTipModel() = default;

void OnnxTipModel::reset() {
    impl_->prev_frame.release();
}

std::optional<TipPeak> OnnxTipModel::locate(const FramePacket& frame, const TipRegion& region) {
    if (!frame.isValid() || frame.format == PixelFormat::Gray8) {
        return std::nullopt;
    }
    if (region.x < 0 || region.y < 0 || region.x + region.width > frame.width ||
        region.y + region.height > frame.height) {
        return std::nullopt;
    }
    const cv::Mat view(frame.height, frame.width, CV_8UC3, const_cast<std::byte*>(frame.data()),
                       static_cast<std::size_t>(frame.stride_bytes));
    int width = 0;
    int height = 0;
    cv::Mat patch;
    if (impl_->roi_softmax_mode) {
        if (region.width != kRoiNativeSize || region.height != kRoiNativeSize) {
            return std::nullopt;
        }
        width = kRoiNativeSize;
        height = kRoiNativeSize;
        patch = view(cv::Rect(region.x, region.y, width, height));
    } else {
        width = (region.width / kDownscale / 8) * 8;
        height = (region.height / kDownscale / 8) * 8;
        if (width < 32 || height < 32) {
            return std::nullopt;
        }
        cv::resize(view(cv::Rect(region.x, region.y, width * kDownscale, height * kDownscale)), impl_->half,
                   cv::Size(width, height), 0.0, 0.0, cv::INTER_AREA);
        patch = impl_->half;
    }

    const auto plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const bool two_frame = (impl_->input_channels == 6 && impl_->roi_softmax_mode);
    impl_->input.resize(static_cast<std::size_t>(two_frame ? 6 : 3) * plane);
    const bool rgb = frame.format == PixelFormat::Rgb8;
    auto fill_channels = [&](const cv::Mat& src, const int channel_offset) {
        for (int y = 0; y < height; ++y) {
            const auto* row = src.ptr<unsigned char>(y);
            for (int x = 0; x < width; ++x) {
                const auto index = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
                for (int channel = 0; channel < 3; ++channel) {
                    const int source = rgb ? 2 - channel : channel;
                    impl_->input[static_cast<std::size_t>(channel_offset + channel) * plane + index] =
                        static_cast<float>(row[x * 3 + source]) / 255.0F;
                }
            }
        }
    };
    if (two_frame) {
        const bool has_prev = !impl_->prev_frame.empty() && impl_->prev_frame.cols == frame.width &&
                              impl_->prev_frame.rows == frame.height;
        const cv::Mat prev_patch = has_prev ? impl_->prev_frame(cv::Rect(region.x, region.y, width, height)) : patch;
        fill_channels(prev_patch, 0);
        fill_channels(patch, 3);
        view.copyTo(impl_->prev_frame);
    } else {
        fill_channels(patch, 0);
    }

    const std::array<std::int64_t, 4> shape{1, two_frame ? 6 : 3, height, width};
    const auto tensor = Ort::Value::CreateTensor<float>(impl_->memory, impl_->input.data(), impl_->input.size(),
                                                        shape.data(), shape.size());
    const char* input_names[] = {"image"};
    if (impl_->roi_softmax_mode) {
        const char* roi_outputs[] = {"xy", "presence", "contact"};
        const auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, roi_outputs, 3);
        const float* xy = outputs[0].GetTensorData<float>();
        const float presence = outputs[1].GetTensorData<float>()[0];
        const float contact = outputs[2].GetTensorData<float>()[0];
        return TipPeak{{static_cast<float>(region.x) + xy[0] * static_cast<float>(region.width),
                        static_cast<float>(region.y) + xy[1] * static_cast<float>(region.height)},
                       presence,
                       contact};
    }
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
