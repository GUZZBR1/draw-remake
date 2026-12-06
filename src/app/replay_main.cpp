#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "app/replay_pipeline.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "capture/video_file_frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/page_diff_engine.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"
#include "tracking/pen_tracker.hpp"
#include "tracking/model_pen_tracker.hpp"
#ifdef DRAWREMAKE_HAS_ONNX
#include "tracking/onnx_tip_model.hpp"
#endif
#include "contact/composite_contact_evidence.hpp"
#include "contact/ink_trail_contact_evidence.hpp"
#include "contact/shadow_contact_evidence.hpp"
#include "ink/ink_engine.hpp"
#include "render/diagnostic_image_renderer.hpp"

namespace {

void printUsage(const char* program) {
    std::cerr << "uso: " << program << " (--synthetic | --input PATH) [opções]\n"
              << "  --output PATH       arquivo JSONL de saída (padrão: stdout)\n"
              << "  --frames N          máximo de frames processados\n"
              << "  --realtime          preserva o ritmo dos timestamps ao reproduzir arquivo\n"
              << "  --synthetic-frames N  frames sintéticos quando --synthetic é usado\n"
              << "  --synthetic-pen       inclui caneta sintética em movimento\n"
              << "  --synthetic-ink       inclui contato e trilha de tinta sintéticos\n"
              << "  --visual-contact      extrai evidência visual de tinta para contato\n"
              << "  --paper-corners X1 Y1 .. X4 Y4        cantos fixos normalizados (TL TR BR BL)\n"
              << "  --track-paper-corners X1 Y1 .. X4 Y4  calibra os cantos e acompanha as bordas\n"
              << "  --pen-model PATH    rastreia a ponta com o modelo ONNX\n"
              << "  --pen-min-score S   score mínimo para declarar a ponta visível\n"
              << "  --model-contact     usa a saída neural contact do modelo ONNX no ContactClassifier\n"
              << "  --pen-tip X Y         aquisição assistida da ponta em coordenadas normalizadas\n"
              << "  --page-diff           emite eventos de diff persistente na folha (Sistema 1)\n"
              << "  --page-diff-crops-dir DIR  salva recortes PNG before/after dos commits em DIR\n";
}

int parseInt(const char* value, const char* name) {
    try {
        return std::stoi(value);
    } catch (...) {
        throw std::runtime_error(std::string("valor inválido para ") + name + ": " + value);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool use_synthetic = false;
    std::string input_path;
    std::string output_path;
    std::string render_debug_path;
    int max_frames = 0;
    int synthetic_frames = 120;
    bool realtime = false;
    bool synthetic_pen = false;
    bool synthetic_ink = false;
    int synthetic_contact_start = 0;
    int synthetic_contact_end = 1 << 28;
    bool visual_contact = false;
    bool model_contact = false;
    bool track_pen = false;
    std::string model_path;
    float model_min_score = drawremake::ModelPenTrackerConfig{}.min_score;
    bool assisted_pen_tip = false;
    bool automatic_pen = true;
    bool fixed_paper = false;
    bool track_paper = false;
    float paper_corners[8]{};
    float pen_tip_x = 0.0F;
    float pen_tip_y = 0.0F;
    bool enable_page_diff = false;
    std::string page_diff_crops_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        try {
            if (arg == "--synthetic") {
                use_synthetic = true;
            } else if (arg == "--input" && i + 1 < argc) {
                input_path = argv[++i];
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--render-debug" && i + 1 < argc) {
                render_debug_path = argv[++i];
            } else if (arg == "--frames" && i + 1 < argc) {
                max_frames = parseInt(argv[++i], "--frames");
            } else if (arg == "--synthetic-frames" && i + 1 < argc) {
                synthetic_frames = parseInt(argv[++i], "--synthetic-frames");
            } else if (arg == "--synthetic-pen") {
                synthetic_pen = true;
            } else if (arg == "--synthetic-contact-start" && i + 1 < argc) {
                synthetic_contact_start = parseInt(argv[++i], "--synthetic-contact-start");
            } else if (arg == "--synthetic-contact-end" && i + 1 < argc) {
                synthetic_contact_end = parseInt(argv[++i], "--synthetic-contact-end");
            } else if (arg == "--synthetic-ink") {
                synthetic_pen = true;
                synthetic_ink = true;
                visual_contact = true;
            } else if (arg == "--pen-model" && i + 1 < argc) {
                model_path = argv[++i];
                track_pen = true;
            } else if (arg == "--pen-min-score" && i + 1 < argc) {
                model_min_score = std::stof(argv[++i]);
            } else if (arg == "--visual-contact") {
                visual_contact = true;
            } else if (arg == "--model-contact") {
                model_contact = true;
            } else if ((arg == "--paper-corners" || arg == "--track-paper-corners") && i + 8 < argc) {
                fixed_paper = arg == "--paper-corners";
                track_paper = !fixed_paper;
                for (int corner = 0; corner < 8; ++corner) {
                    paper_corners[corner] = std::stof(argv[++i]);
                }
            } else if (arg == "--track-pen") {
                track_pen = true;
            } else if (arg == "--pen-tip" && i + 2 < argc) {
                pen_tip_x = std::stof(argv[++i]);
                pen_tip_y = std::stof(argv[++i]);
                track_pen = true;
                assisted_pen_tip = true;
            } else if (arg == "--no-auto-pen") {
                automatic_pen = false;
            } else if (arg == "--realtime") {
                realtime = true;
            } else if (arg == "--page-diff") {
                enable_page_diff = true;
            } else if (arg == "--page-diff-crops-dir" && i + 1 < argc) {
                enable_page_diff = true;
                page_diff_crops_dir = argv[++i];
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

    if (use_synthetic == !input_path.empty()) {
        printUsage(argv[0]);
        return 2;
    }

    try {
        std::unique_ptr<drawremake::FrameSource> source;
        if (use_synthetic) {
            drawremake::SyntheticSceneSpec spec;
            spec.frame_count = synthetic_frames;
            spec.pen_enabled = synthetic_pen;
            spec.pen_contact_enabled = synthetic_ink;
            spec.pen_contact_start_frame = synthetic_contact_start;
            spec.pen_contact_end_frame = synthetic_contact_end;
            spec.ink_enabled = synthetic_ink;
            spec.shadow_enabled = synthetic_ink;
            if (synthetic_pen) {
                track_pen = true;
            }
            source = std::make_unique<drawremake::SyntheticFrameSource>(spec);
        } else {
            source = std::make_unique<drawremake::VideoFileFrameSource>(input_path);
        }

        std::ofstream output_file;
        std::ostream* output_stream = &std::cout;
        if (!output_path.empty()) {
            output_file.open(output_path);
            if (!output_file) {
                std::cerr << "erro: não foi possível abrir saída: " << output_path << '\n';
                return 1;
            }
            output_stream = &output_file;
        }

        drawremake::PaperTrackerConfig paper_config;
        if (fixed_paper || track_paper) {
            drawremake::Quad corners{};
            for (int corner = 0; corner < 4; ++corner) {
                corners[corner] = {paper_corners[corner * 2], paper_corners[corner * 2 + 1]};
            }
            (track_paper ? paper_config.calibrated_corners_normalized : paper_config.fixed_corners_normalized) = corners;
        }
        drawremake::PaperTracker tracker(paper_config);
        drawremake::Telemetry telemetry;
        drawremake::JsonlWriter writer(*output_stream);
        std::unique_ptr<drawremake::PenTracker> pen_tracker;
        if (track_pen) {
            drawremake::PenTrackerConfig pen_config;
            if (assisted_pen_tip) {
                pen_config.assisted_tip_normalized = drawremake::Point2f{pen_tip_x, pen_tip_y};
            }
            pen_config.automatic_acquisition = automatic_pen && !assisted_pen_tip;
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
        drawremake::ShadowContactEvidenceExtractor shadow_evidence;
        drawremake::InkTrailContactEvidenceExtractor ink_evidence;
        drawremake::CompositeContactEvidenceExtractor contact_evidence;
        contact_evidence.addExtractor(&shadow_evidence);
        contact_evidence.addExtractor(&ink_evidence);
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
        ModelContactEvidenceExtractor model_contact_evidence;
        drawremake::ContactClassifier contact_classifier;
        drawremake::InkEngine ink;
        drawremake::PenObserver* observer = pen_tracker.get();
        if (model_tracker != nullptr) {
            observer = model_tracker.get();
        }
        drawremake::ReplayModules modules{.pen = observer};
        if (model_contact && observer != nullptr) {
            modules.contact_evidence = &model_contact_evidence;
            modules.contact_classifier = &contact_classifier;
            modules.ink = &ink;
        } else if (visual_contact && observer != nullptr) {
            modules.contact_evidence = &contact_evidence;
            modules.contact_classifier = &contact_classifier;
            modules.ink = &ink;
        }
        std::unique_ptr<drawremake::PageDiffEngine> page_diff_engine;
        if (enable_page_diff) {
            drawremake::PageDiffConfig diff_config;
            diff_config.include_crops = !page_diff_crops_dir.empty();
            page_diff_engine = std::make_unique<drawremake::PageDiffEngine>(diff_config);
            modules.page_diff = page_diff_engine.get();
            if (!page_diff_crops_dir.empty()) {
                std::filesystem::create_directories(page_diff_crops_dir);
                modules.page_diff_crop_exporter =
                    [crops_dir = std::filesystem::path(page_diff_crops_dir)](const drawremake::PageDiffEvent& event,
                                                                             std::string& after_path,
                                                                             std::string& before_path) {
                        const std::string prefix = "event_" + std::to_string(event.event_id);
                        if (event.after_crop.isValid()) {
                            const auto p = crops_dir / (prefix + "_after.png");
                            if (drawremake::savePageCropPng(event.after_crop, p.string())) {
                                after_path = p.string();
                            }
                        }
                        if (event.before_crop.isValid()) {
                            const auto p = crops_dir / (prefix + "_before.png");
                            if (drawremake::savePageCropPng(event.before_crop, p.string())) {
                                before_path = p.string();
                            }
                        }
                    };
            }
        }
        std::unique_ptr<drawremake::DiagnosticImageRenderer> diagnostic_renderer;
        if (!render_debug_path.empty()) {
            diagnostic_renderer = std::make_unique<drawremake::DiagnosticImageRenderer>(
                drawremake::DiagnosticImageRendererConfig{render_debug_path});
            modules.frame_observer = [&diagnostic_renderer](const drawremake::ReplayFrameSnapshot& snapshot) {
                diagnostic_renderer->render(snapshot);
            };
        }
        drawremake::ReplayOptions options;
        options.max_frames = max_frames;
        options.realtime = realtime;
        const auto summary = runReplay(*source, tracker, telemetry, writer, options, modules);

        std::cerr << "frames=" << summary.frames_read << " valid=" << summary.frames_valid
                  << " paper_locked=" << summary.paper_locked << " detecting=" << summary.paper_detecting
                  << " degraded=" << summary.paper_degraded << " lost=" << summary.paper_lost
                  << " pen_tracking=" << summary.pen_tracking << " pen_coasting=" << summary.pen_coasting
                  << " pen_lost=" << summary.pen_lost << " contact_touch=" << summary.contact_touch
                  << " contact_uncertain=" << summary.contact_uncertain << " ink_points=" << summary.ink_points_committed;
        if (enable_page_diff) {
            std::cerr << " page_diff_events=" << summary.page_diff_events;
        }
        std::cerr << '\n';
        return summary.frames_read > 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "erro: " << error.what() << '\n';
        return 1;
    }
}
