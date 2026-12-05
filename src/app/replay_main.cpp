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

namespace {

void printUsage(const char* program) {
    std::cerr << "uso: " << program << " (--synthetic | --input PATH) [opções]\n"
              << "  --output PATH       arquivo JSONL de saída (padrão: stdout)\n"
              << "  --frames N          máximo de frames processados\n"
              << "  --realtime          preserva o ritmo dos timestamps ao reproduzir arquivo\n"
              << "  --synthetic-frames N  frames sintéticos quando --synthetic é usado\n"
              << "  --synthetic-pen       inclui caneta sintética em movimento\n"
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
    int max_frames = 0;
    int synthetic_frames = 120;
    bool realtime = false;
    bool synthetic_pen = false;
    bool track_pen = false;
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
            } else if (arg == "--frames" && i + 1 < argc) {
                max_frames = parseInt(argv[++i], "--frames");
            } else if (arg == "--synthetic-frames" && i + 1 < argc) {
                synthetic_frames = parseInt(argv[++i], "--synthetic-frames");
            } else if (arg == "--synthetic-pen") {
                synthetic_pen = true;
            } else if (arg == "--pen-tip" && i + 2 < argc) {
                pen_tip_x = std::stof(argv[++i]);
                pen_tip_y = std::stof(argv[++i]);
                track_pen = true;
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
            if (synthetic_pen && !track_pen) {
                pen_tip_x = spec.pen_start_normalized.x;
                pen_tip_y = spec.pen_start_normalized.y;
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

        drawremake::PaperTracker tracker;
        drawremake::Telemetry telemetry;
        drawremake::JsonlWriter writer(*output_stream);
        std::unique_ptr<drawremake::PenTracker> pen_tracker;
        if (track_pen) {
            drawremake::PenTrackerConfig pen_config;
            pen_config.assisted_tip_normalized = drawremake::Point2f{pen_tip_x, pen_tip_y};
            pen_tracker = std::make_unique<drawremake::PenTracker>(pen_config);
        }
        drawremake::ReplayOptions options;
        options.max_frames = max_frames;
        options.realtime = realtime;
        const auto summary = runReplay(*source, tracker, telemetry, writer, options, pen_tracker.get());

        std::cerr << "frames=" << summary.frames_read << " valid=" << summary.frames_valid
                  << " paper_locked=" << summary.paper_locked << " detecting=" << summary.paper_detecting
                  << " degraded=" << summary.paper_degraded << " lost=" << summary.paper_lost
                  << " pen_tracking=" << summary.pen_tracking << " pen_coasting=" << summary.pen_coasting
                  << " pen_lost=" << summary.pen_lost << '\n';
        return summary.frames_read > 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "erro: " << error.what() << '\n';
        return 1;
    }
}
