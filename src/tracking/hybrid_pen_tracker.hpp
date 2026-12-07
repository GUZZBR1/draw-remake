#pragma once

#include "tracking/gradient_pen_tracker.hpp"

namespace drawremake {

// Fusão mínima A+B: a detecção neural reancora o rastreador de gradientes e vale sozinha quando
// confiante; nos frames em que o modelo falha, a Linha B segue a ponta a partir da última âncora.
class HybridPenTracker : public PenObserver {
public:
    // `max_follow_frames`: quantos frames a Linha B pode seguir sem nova âncora neural antes de declarar a ponta perdida.
    HybridPenTracker(PenObserver& detector, GradientPenTracker& follower, int max_follow_frames = 15)
        : detector_(detector), follower_(follower), max_follow_frames_(max_follow_frames) {}

    [[nodiscard]] PenObservation update(const FramePacket& frame, const PaperState& paper) override {
        PenObservation detected = detector_.update(frame, paper);
        if (detected.tip_visible && detected.tip_image.has_value()) {
            follower_.reseed(*detected.tip_image);
            since_anchor_ = 0;
        } else if (since_anchor_ <= max_follow_frames_) {
            ++since_anchor_;
        }
        const PenObservation followed = follower_.update(frame, paper);
        if (detected.tip_visible) {
            return detected;
        }
        return since_anchor_ <= max_follow_frames_ ? followed : detected;
    }

private:
    PenObserver& detector_;
    GradientPenTracker& follower_;
    int max_follow_frames_;
    int since_anchor_ = 1 << 20;
};

}  // namespace drawremake
