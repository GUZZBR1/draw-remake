find_package(GTest REQUIRED)

add_executable(drawremake_unit_tests
    unit/test_frame_sources.cpp
    unit/test_homography.cpp
    unit/test_jsonl.cpp
    unit/test_paper_tracker.cpp
    unit/test_telemetry.cpp
)

target_link_libraries(drawremake_unit_tests
    PRIVATE
        DrawRemake::core
        GTest::gtest_main
        ${OpenCV_LIBS}
)

target_include_directories(drawremake_unit_tests PRIVATE ${OpenCV_INCLUDE_DIRS})

target_compile_features(drawremake_unit_tests PRIVATE cxx_std_20)

include(GoogleTest)
gtest_discover_tests(drawremake_unit_tests)
