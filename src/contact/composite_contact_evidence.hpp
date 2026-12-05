#pragma once

#include <vector>

#include "contact/contact_classifier.hpp"

namespace drawremake {

class CompositeContactEvidenceExtractor final : public ContactEvidenceExtractor {
public:
    void addExtractor(ContactEvidenceExtractor* extractor) {
        if (extractor != nullptr) {
            extractors_.push_back(extractor);
        }
    }

    [[nodiscard]] ContactFeatures extract(const FramePacket& frame, const PenObservation& pen) override;

private:
    std::vector<ContactEvidenceExtractor*> extractors_;
};

}  // namespace drawremake
