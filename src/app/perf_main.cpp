#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "app/replay_pipeline.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "capture/video_file_frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"
#include "tracking/pen_tracker.hpp"
#include "tracking/model_pen_tracker.hpp"
#ifdef DRAWREMAKE_HAS_ONNX
#include "tracking/onnx_tip_model.hpp"
#endif
#include "contact/contact_classifier.hpp"
#include "ink/ink_engine.hpp"

namespace {

void printUsage(const char* program) {
    std::cerr << "uso: " << program << " [--frames N] [--width N] [--height N] [--input PATH]\n"
              << "       [--track-paper-corners X1 Y1 .. X4 Y4] [--pen-model PATH] [--pen-min-score S]\n";
}

int parseInt(const char* value, const char* name) {
    try {
        return std::stoi(value);
    } catch (...) {
        throw std::runtime_error(std::string("valor inválido para ") + name + ": " + value);
    }
}

void printStage(const char* name, const drawremake::StageStats& stats, bool trailing_comma) {
    std::cout << "    \"" << name << "\":{\"count\":" << stats.count << ",\"mean_ns\":" << stats.mean_ns
              << ",\"p50_ns\":" << stats.p50_ns << ",\"p95_ns\":" << stats.p95_ns
              << ",\"p99_ns\":" << stats.p99_ns << ",\"max_ns\":" << stats.max_ns << "}"
              << (trailing_comma ? ",\n" : "\n");
}

}  // namespace

int main(int argc, char** argv) {
    int frames = 300;
    int width = 640;
    int height = 480;
    std::string input_path;
    bool track_pen = false;
    std::string model_path;
    float model_min_score = drawremake::ModelPenTrackerConfig{}.min_score;
    bool assisted_pen_tip = false;
    bool visual_contact = false;
    std::optional<drawremake::Quad> calibrated_corners;
    float pen_tip_x = 0.0F;
    float pen_tip_y = 0.0F;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        try {
            if (arg == "--frames" && i + 1 < argc) {
                frames = parseInt(argv[++i], "--frames");
            } else if (arg == "--width" && i + 1 < argc) {
                width = parseInt(argv[++i], "--width");
            } else if (arg == "--height" && i + 1 < argc) {
                height = parseInt(argv[++i], "--height");
            } else if (arg == "--input" && i + 1 < argc) {
                input_path = argv[++i];
            } else if (arg == "--track-paper-corners" && i + 8 < argc) {
                drawremake::Quad corners{};
                for (auto& corner : corners) {
                    corner.x = std::stof(argv[++i]);
                    corner.y = std::stof(argv[++i]);
                }
                calibrated_corners = corners;
            } else if (arg == "--pen-model" && i + 1 < argc) {
                model_path = argv[++i];
                track_pen = true;
            } else if (arg == "--pen-min-score" && i + 1 < argc) {
                model_min_score = std::stof(argv[++i]);
            } else if (arg == "--visual-contact") {
                visual_contact = true;
            } else if (arg == "--pen-tip" && i + 2 < argc) {
                pen_tip_x = std::stof(argv[++i]);
                pen_tip_y = std::stof(argv[++i]);
                track_pen = true;
                assisted_pen_tip = true;
            } else if (arg == "--help") {
                printUsage(argv[0]);
                return 0;
            } else {
                printUsage(argv[0]);
                return 2;
            }
        } catch (const std::exception& error) {
            std::cerr << "erro: " << error.what() << '\n';
            return 2;
        }
    }

    try {
        std::unique_ptr<drawremake::FrameSource> source;
        if (input_path.empty()) {
            drawremake::SyntheticSceneSpec spec;
            spec.width = width;
            spec.height = height;
            spec.frame_count = frames;
            spec.pen_enabled = true;
            spec.pen_contact_enabled = visual_contact;
            spec.ink_enabled = visual_contact;
            spec.shadow_enabled = visual_contact;
            track_pen = true;
            source = std::make_unique<drawremake::SyntheticFrameSource>(spec);
        } else {
            source = std::make_unique<drawremake::VideoFileFrameSource>(input_path);
        }

        drawremake::PaperTrackerConfig paper_config;
        paper_config.calibrated_corners_normalized = calibrated_corners;
        drawremake::PaperTracker tracker(paper_config);
        drawremake::Telemetry telemetry(8192);
        std::ostringstream discarded_output;
        drawremake::JsonlWriter writer(discarded_output);
        std::unique_ptr<drawremake::PenTracker> pen_tracker;
        if (track_pen) {
            drawremake::PenTrackerConfig pen_config;
            if (assisted_pen_tip) {
                pen_config.assisted_tip_normalized = drawremake::Point2f{pen_tip_x, pen_tip_y};
            }
            pen_tracker = std::make_unique<drawremake::PenTracker>(pen_config);
        }
        std::unique_ptr<drawremake::PenObserver> model_tracker;
#ifdef DRAWREMAKE_HAS_ONNX
        std::unique_ptr<drawremake::OnnxTipModel> tip_model;
        if (!model_path.empty()) {
            tip_model = std::make_unique<drawremake::OnnxTipModel>(model_path);
            model_tracker = std::make_unique<drawremake::ModelPenTracker>(
                *tip_model, drawremake::ModelPenTrackerConfig{.min_score = model_min_score});
        }
#else
        (void)model_min_score;
        if (!model_path.empty()) {
            throw std::runtime_error("--pen-model requer build com DRAWREMAKE_ONNXRUNTIME_ROOT");
        }
#endif
        class ModelContactEvidenceExtractor final : public drawremake::ContactEvidenceExtractor {
        public:
            [[nodiscard]] drawremake::ContactFeatures extract(const drawremake::FramePacket& frame,
                                                              const drawremake::PenObservation& pen) override {
                drawremake::ContactFeatures f;
                f.sequence = frame.sequence;
                f.timestamp_ns = frame.timestamp_ns;
                f.pen_visible = pen.tip_visible;
                if (pen.contact_probability.has_value()) {
                    f.touch_score = *pen.contact_probability;
                    f.evidence_confidence = pen.confidence;
                }
                return f;
            }
        };
        ModelContactEvidenceExtractor contact_evidence;
        drawremake::ContactClassifier contact_classifier;
        drawremake::InkEngine ink;
        drawremake::PenObserver* observer = pen_tracker.get();
        if (model_tracker != nullptr) {
            observer = model_tracker.get();
        }
        drawremake::ReplayModules modules{.pen = observer};
        if (visual_contact) {
            if (model_tracker == nullptr) {
                throw std::runtime_error("--visual-contact em drawremake_perf requer --pen-model");
            }
            modules.contact_evidence = &contact_evidence;
            modules.contact_classifier = &contact_classifier;
            modules.ink = &ink;
        }
        drawremake::ReplayOptions options;
        options.max_frames = frames;
        const auto summary = runReplay(*source, tracker, telemetry, writer, options, modules);

        std::cout << std::fixed;
        std::cout << "{\n  \"frames_read\":" << summary.frames_read << ",\n"
                  << "  \"frames_valid\":" << summary.frames_valid << ",\n"
                  << "  \"paper_locked\":" << summary.paper_locked << ",\n"
                  << "  \"stages\":{\n";
        printStage("paper", telemetry.stats(drawremake::Stage::Paper), true);
        printStage("tracking", telemetry.stats(drawremake::Stage::Tracking), true);
        printStage("contact", telemetry.stats(drawremake::Stage::Contact), true);
        printStage("ink", telemetry.stats(drawremake::Stage::Ink), true);
        printStage("total", telemetry.stats(drawremake::Stage::Total), false);
        std::cout << "  }\n}\n";
        return summary.frames_read > 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "erro: " << error.what() << '\n';
        return 1;
    }
}
