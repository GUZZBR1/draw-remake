target_sources(drawremake_core
    PRIVATE
        app/replay_pipeline.cpp
        capture/opencv_frame_adapter.cpp
        capture/synthetic_frame_source.cpp
        capture/video_file_frame_source.cpp
        contact/contact_classifier.cpp
        contact/composite_contact_evidence.cpp
        contact/ink_trail_contact_evidence.cpp
        contact/shadow_contact_evidence.cpp
        core/homography.cpp
        core/jsonl.cpp
        ink/ink_engine.cpp
        paper/paper_tracker.cpp
        render/diagnostic_image_renderer.cpp
        telemetry/telemetry.cpp
        tracking/pen_detector.cpp
        tracking/pen_tracker.cpp
)

add_executable(drawremake_replay app/replay_main.cpp)
target_link_libraries(drawremake_replay PRIVATE DrawRemake::core)

add_executable(drawremake_perf app/perf_main.cpp)
target_link_libraries(drawremake_perf PRIVATE DrawRemake::core)
