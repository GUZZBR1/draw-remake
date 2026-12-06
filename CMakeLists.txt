cmake_minimum_required(VERSION 3.22)

project(DrawRemake VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(DRAWREMAKE_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime 1.32.0 root (include/, lib/); enables --pen-model")
option(DRAWREMAKE_BUILD_TESTS "Build DrawRemake tests" ON)
option(DRAWREMAKE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio imgcodecs calib3d)

add_library(drawremake_core)
add_library(DrawRemake::core ALIAS drawremake_core)

target_include_directories(drawremake_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)

target_compile_features(drawremake_core PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(drawremake_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    if(DRAWREMAKE_WARNINGS_AS_ERRORS)
        target_compile_options(drawremake_core PRIVATE -Werror)
    endif()
endif()

target_link_libraries(drawremake_core PRIVATE ${OpenCV_LIBS})

add_subdirectory(src)

if(DRAWREMAKE_BUILD_TESTS)
    include(CTest)
    enable_testing()
    add_subdirectory(tests)
endif()
