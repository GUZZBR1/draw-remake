#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "app/replay_pipeline.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "capture/video_file_frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"
#include "tracking/pen_tracker.hpp"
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
              << "  --pen-tip X Y         aquisição assistida da ponta em coordenadas normalizadas\n";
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
    bool track_pen = false;
    bool assisted_pen_tip = false;
    bool automatic_pen = true;
    bool fixed_paper = false;
    float paper_corners[8]{};
    float pen_tip_x = 0.0F;
    float pen_tip_y = 0.0F;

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
            } else if (arg == "--visual-contact") {
                visual_contact = true;
            } else if (arg == "--paper-corners" && i + 8 < argc) {
                fixed_paper = true;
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
        if (fixed_paper) {
            drawremake::Quad corners{};
            for (int corner = 0; corner < 4; ++corner) {
                corners[corner] = {paper_corners[corner * 2], paper_corners[corner * 2 + 1]};
            }
            paper_config.fixed_corners_normalized = corners;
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
        drawremake::ShadowContactEvidenceExtractor shadow_evidence;
        drawremake::InkTrailContactEvidenceExtractor ink_evidence;
        drawremake::CompositeContactEvidenceExtractor contact_evidence;
        contact_evidence.addExtractor(&shadow_evidence);
        contact_evidence.addExtractor(&ink_evidence);
        drawremake::ContactClassifier contact_classifier;
        drawremake::InkEngine ink;
        drawremake::ReplayModules modules{.pen = pen_tracker.get()};
        if (visual_contact && pen_tracker != nullptr) {
            modules.contact_evidence = &contact_evidence;
            modules.contact_classifier = &contact_classifier;
            modules.ink = &ink;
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
                  << " contact_uncertain=" << summary.contact_uncertain << " ink_points=" << summary.ink_points_committed << '\n';
        return summary.frames_read > 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "erro: " << error.what() << '\n';
        return 1;
    }
}
