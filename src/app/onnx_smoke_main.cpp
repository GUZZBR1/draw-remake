#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Shape = std::vector<std::int64_t>;

void printUsage(const char* program) {
    std::cerr << "uso: " << program << " MODEL.onnx [--input name=d0,d1,...]\n";
}

Shape parseShape(const std::string& text) {
    Shape shape;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t comma = text.find(',', begin);
        const std::string part = text.substr(begin, comma == std::string::npos ? comma : comma - begin);
        if (part.empty()) {
            throw std::runtime_error("dimensao vazia em --input");
        }
        const long long value = std::stoll(part);
        if (value <= 0 || value > 4096) {
            throw std::runtime_error("dimensao fora do intervalo em --input: " + part);
        }
        shape.push_back(static_cast<std::int64_t>(value));
        if (comma == std::string::npos) {
            break;
        }
        begin = comma + 1;
    }
    return shape;
}

std::int64_t fallbackDimension(std::size_t index, std::size_t rank) {
    if (index == 0) {
        return 1;
    }
    if (rank >= 3 && index == 1) {
        return 3;
    }
    return 64;
}

std::size_t elementCount(const Shape& shape) {
    std::size_t count = 1;
    for (const std::int64_t dimension : shape) {
        if (dimension <= 0) {
            throw std::runtime_error("dimensao nao positiva apos resolucao dinamica");
        }
        count *= static_cast<std::size_t>(dimension);
        if (count > 16'000'000U) {
            throw std::runtime_error("tensor de smoke excede 16 milhoes de elementos");
        }
    }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    std::unordered_map<std::string, Shape> overrides;
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--input" && i + 1 < argc) {
                const std::string spec = argv[++i];
                const std::size_t equals = spec.find('=');
                if (equals == std::string::npos || equals == 0) {
                    throw std::runtime_error("--input deve ter forma name=d0,d1,...");
                }
                overrides[spec.substr(0, equals)] = parseShape(spec.substr(equals + 1));
            } else {
                printUsage(argv[0]);
                return 2;
            }
        }

        Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "drawremake-onnx-smoke"};
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        Ort::Session session{environment, model_path.c_str(), options};
        Ort::AllocatorWithDefaultOptions allocator;
        Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<std::string> input_name_storage;
        std::vector<const char*> input_names;
        std::vector<std::vector<float>> input_data;
        std::vector<Ort::Value> input_values;
        const std::size_t input_count = session.GetInputCount();
        input_name_storage.reserve(input_count);
        input_data.reserve(input_count);
        input_values.reserve(input_count);
        for (std::size_t i = 0; i < input_count; ++i) {
            auto allocated = session.GetInputNameAllocated(i, allocator);
            input_name_storage.emplace_back(allocated.get());
            const std::string& name = input_name_storage.back();

            const auto type_info = session.GetInputTypeInfo(i);
            if (type_info.GetONNXType() != ONNX_TYPE_TENSOR) {
                throw std::runtime_error("entrada nao tensorial nao suportada pelo smoke: " + name);
            }
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("entrada nao float32 nao suportada pelo smoke: " + name);
            }
            Shape shape = tensor_info.GetShape();
            if (shape.empty()) {
                throw std::runtime_error("entrada escalar nao suportada pelo smoke: " + name);
            }
            const auto override_it = overrides.find(name);
            if (override_it != overrides.end()) {
                if (override_it->second.size() != shape.size()) {
                    throw std::runtime_error("shape override com rank divergente para entrada: " + name);
                }
                shape = override_it->second;
            }
            for (std::size_t dimension = 0; dimension < shape.size(); ++dimension) {
                if (shape[dimension] <= 0) {
                    shape[dimension] = fallbackDimension(dimension, shape.size());
                }
            }

            input_data.emplace_back(elementCount(shape), 0.0F);
            input_names.push_back(name.c_str());
            input_values.push_back(Ort::Value::CreateTensor<float>(
                memory, input_data.back().data(), input_data.back().size(), shape.data(), shape.size()));
        }

        for (const auto& override_entry : overrides) {
            const std::string& name = override_entry.first;
            if (std::find(input_name_storage.begin(), input_name_storage.end(), name) == input_name_storage.end()) {
                throw std::runtime_error("shape override para entrada inexistente: " + name);
            }
        }

        std::vector<std::string> output_name_storage;
        std::vector<const char*> output_names;
        const std::size_t output_count = session.GetOutputCount();
        output_name_storage.reserve(output_count);
        for (std::size_t i = 0; i < output_count; ++i) {
            auto allocated = session.GetOutputNameAllocated(i, allocator);
            output_name_storage.emplace_back(allocated.get());
            output_names.push_back(output_name_storage.back().c_str());
        }
        if (output_count == 0) {
            throw std::runtime_error("modelo sem outputs");
        }

        auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_values.data(), input_count,
                                   output_names.data(), output_count);
        std::cout << "ok inputs=" << input_count << " outputs=" << outputs.size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "erro: " << error.what() << '\n';
        return 1;
    }
}
