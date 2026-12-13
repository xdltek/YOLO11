/**
 * @file rpp_infer_engine.cpp
 * @brief Reusable OpenRT inference engine wrapper implementation.
 */
#include "rpp_infer_engine.h"
#include "rpp_yolo11_attention.h"

#include "logger.h"
#include "parser_api.h"
#include "sampleCommon.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

namespace
{
constexpr std::size_t kBuilderWorkspaceBytes = std::size_t{1} << 30;
using BuildClock = std::chrono::steady_clock;

void reportBuildTime(const char* stage, BuildClock::time_point start)
{
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        BuildClock::now() - start);
    std::cout << "[ENGINE  ] " << stage << " ready in " << elapsed.count()
              << " ms." << std::endl;
}

infer1::ITensor* findTensorByName(infer1::INetworkDefinition& network,
                                  const std::string& name)
{
    for (int layer_index = 0; layer_index < network.getNbLayers(); ++layer_index) {
        infer1::ILayer* layer = network.getLayer(layer_index);
        for (int output_index = 0; output_index < layer->getNbOutputs(); ++output_index) {
            infer1::ITensor* tensor = layer->getOutput(output_index);
            if (tensor != nullptr && tensor->getName() != nullptr &&
                name == tensor->getName()) {
                return tensor;
            }
        }
    }
    return nullptr;
}
} // namespace

RppInferEngine::~RppInferEngine() = default;

/**
 * @brief Build the OpenRT engine from ONNX and prepare device binding buffers.
 */
bool RppInferEngine::init()
{
    std::cout << "[ENGINE  ] Building an in-memory BF16 engine from complete ONNX: "
              << onnx_model_path_ << std::endl;
    // Create the builder, network, and config objects that turn ONNX into an executable engine.
    std::unique_ptr<infer1::IBuilder> builder {infer1::createInferBuilder(sample::gLogger.getLogger())};
    if (builder == nullptr) {
        std::cerr << "Unable to create builder object." << std::endl;
        return false;
    }
    builder->setConfigPtr(&engine_config_);
    std::unique_ptr<infer1::INetworkDefinition> network {builder->createNetwork()};
    if (network == nullptr) {
        std::cerr << "Unable to create network object." << std::endl;
        return false;
    }

    std::unique_ptr<infer1::IBuilderConfig> config {builder->createBuilderConfig()};
    if (config == nullptr) {
        std::cerr << "Unable to create config object." << std::endl;
        return false;
    }

    // Parse the configured ONNX file into the runtime network definition.
    std::unique_ptr<onnxparser::IParser> parser {onnxparser::createParser(*network, sample::gLogger.getLogger())};
    if (parser == nullptr) {
        std::cerr << "Unable to parse ONNX model file: " << onnx_model_path_ << std::endl;
        return false;
    }
    std::vector<char> onnx_bytes;
    if (!read_onnx_file(onnx_model_path_, onnx_bytes) || !parse_onnx_model(*parser, onnx_bytes)) {
        return false;
    }

    // OpenRT removes the unit batch dimension when parsing static exports.
    if (network->getNbInputs() != 1 || network->getNbOutputs() != 1) {
        std::cerr << "YOLO11 detect requires one input and one output." << std::endl;
        return false;
    }
    auto* input = network->getInput(0);
    const auto input_dims = input->getDimensions();
    if (input_dims.nbDims != 3 || input_dims.d[0] != 3 ||
        input->getType() != infer1::DataType::kFLOAT) {
        std::cerr << "Expected FP32 YOLO11 input [1,3,H,W]." << std::endl;
        return false;
    }
    const int height = input_dims.d[1];
    const int width = input_dims.d[2];
    if (!((width == 640 && height == 640) || (width == 960 && height == 960) ||
          (width == 1280 && height == 1024) || (width == 1920 && height == 1088))) {
        std::cerr << "Unsupported YOLO11 input size " << width << "x" << height
                  << ". Expected 640x640, 960x960, 1280x1024 or 1920x1088." << std::endl;
        return false;
    }

    constexpr int strides[] = {8, 16, 32};
    const auto stride_rows = [width, height](int stride) {
        return (width / stride) * (height / stride);
    };
    const int output_rows = stride_rows(8) + stride_rows(16) + stride_rows(32);
    constexpr int feature_count = 84;
    infer1::ITensor* raw_output = network->getOutput(0);
    const infer1::Dims raw_dims = raw_output->getDimensions();
    if (raw_output->getType() != infer1::DataType::kFLOAT || raw_dims.nbDims != 2 ||
        raw_dims.d[0] != feature_count || raw_dims.d[1] != output_rows) {
        std::cerr << "Expected YOLO11 COCO80 detect output [1,84," << output_rows
                  << "] without embedded NMS." << std::endl;
        return false;
    }
    input_width_ = width;
    input_height_ = height;
    input_name_ = input->getName();
    input_data_type_ = use_bf16_input_ ? infer1::DataType::kBF : infer1::DataType::kFLOAT;
    auto* stem = findTensorByName(*network, "/model.3/act/Mul_output_0");
    if (!stem || stem->getDimensions().nbDims != 3) {
        std::cerr << "Missing YOLO11 backbone output at stride 8." << std::endl;
        return false;
    }
    const int channels = stem->getDimensions().d[0];
    const bool wide_model = channels > 256;
    // The widest detection head needs per-scale logits even at 640x640.
    const bool planar_dfl_output = wide_model || output_rows > 8400;
    if (planar_dfl_output && channels > 128) {
        stages_ = std::make_unique<yolo11::DetectionStages>();
        yolo11::StageOptions options;
        options.input_type = input_data_type_;
        options.two_blocks = findTensorByName(
            *network, "/model.10/m/m.1/attn/MatMul_1_output_0") != nullptr;
        options.writeback_scratch = wide_model || (options.two_blocks && height == 1088);
        options.split_classifier = wide_model && height == 1088;
        if (!stages_->build(onnx_bytes, *network, options)) {
            std::cerr << "Unable to build YOLO11 stages." << std::endl;
            return false;
        }
    } else if (use_bf16_input_) {
        input->setType(input_data_type_);
        input->setAllowedFormats(1U << static_cast<unsigned>(infer1::TensorFormat::kLINEAR));
    }

    network->unmarkOutput(*raw_output);
    if (planar_dfl_output) {
        const std::string head_prefix = "/model.23";
        std::size_t total_rows = 0U;
        for (int scale = 0; scale < 3; ++scale) {
            const std::string regression_name = head_prefix +
                (scale == 0 ? "/Reshape_output_0" :
                 "/Reshape_" + std::to_string(scale) + "_output_0");
            const std::string class_name = head_prefix +
                "/Reshape_" + std::to_string(scale + 3) + "_output_0";
            infer1::ITensor* regression = findTensorByName(*network, regression_name);
            infer1::ITensor* class_logits = findTensorByName(*network, class_name);
            if (regression == nullptr || class_logits == nullptr) {
                std::cerr << "Unable to locate YOLO11 per-scale tensors for stride "
                          << strides[scale] << '.' << std::endl;
                return false;
            }
            const infer1::Dims regression_dims = regression->getDimensions();
            const infer1::Dims class_dims = class_logits->getDimensions();
            if (regression_dims.nbDims != 2 || class_dims.nbDims != 2 ||
                regression_dims.d[0] != 64 || regression_dims.d[1] != stride_rows(strides[scale]) ||
                class_dims.d[0] <= 0 ||
                class_dims.d[1] != regression_dims.d[1]) {
                std::cerr << "Invalid YOLO11 DFL frontier tensors." << std::endl;
                return false;
            }
            if (class_dims.d[0] != feature_count - 4) {
                std::cerr << "Unexpected YOLO11 class count at stride "
                          << strides[scale] << '.' << std::endl;
                return false;
            }
            total_rows += static_cast<std::size_t>(regression_dims.d[1]);

            // Export raw class logits at the same complete Detect frontier as
            // regression. The device-side row pack applies sigmoid explicitly;
            // this avoids relying on an appended activation surviving OpenRT's
            // external-output lowering for every supported model size.
            infer1::ITensor* tensors[] = {regression, class_logits};
            const char* roles[] = {"reg", "cls"};
            for (int role = 0; role < 2; ++role) {
                infer1::IIdentityLayer* output = network->addIdentity(*tensors[role]);
                if (output == nullptr) return false;
                const infer1::DataType boundary_type = infer1::DataType::kBF;
                output->setPrecision(boundary_type);
                output->setOutputType(0, boundary_type);
                output->getOutput(0)->setType(boundary_type);
                const std::string output_name =
                    "yolo11_dfl_" + std::string(roles[role]) + "_stride_" +
                    std::to_string(strides[scale]) + "_bf16";
                output->getOutput(0)->setName(output_name.c_str());
                network->markOutput(*output->getOutput(0));
            }
        }
        if (total_rows != static_cast<std::size_t>(output_rows)) {
            std::cerr << "YOLO11 DFL scale rows do not match the native output."
                      << std::endl;
            return false;
        }
        output_is_planar_dfl_ = true;
        std::cout << "[ENGINE  ] SRAM-safe DFL output: BF16 regression/class "
                     "bindings across 3 scales; rows="
                  << total_rows << std::endl;
    }
    else {
        infer1::IShuffleLayer* transpose = network->addShuffle(*raw_output);
        if (transpose == nullptr) {
            std::cerr << "Unable to add the YOLO11 output transpose." << std::endl;
            return false;
        }
        infer1::Permutation permutation{};
        permutation.order[0] = 1;
        permutation.order[1] = 0;
        transpose->setFirstTranspose(permutation);
        infer1::IIdentityLayer* normalized_output =
            network->addIdentity(*transpose->getOutput(0));
        if (normalized_output == nullptr) return false;
        normalized_output->setPrecision(infer1::DataType::kFLOAT);
        normalized_output->setOutputType(0, infer1::DataType::kFLOAT);
        normalized_output->getOutput(0)->setType(infer1::DataType::kFLOAT);
        normalized_output->getOutput(0)->setName("yolo11_rows_fp32");
        network->markOutput(*normalized_output->getOutput(0));
    }

    std::vector<std::vector<float>> attention_weights;
    if (planar_dfl_output && !stages_) {
        tileYolo11Attention(*network, attention_weights);
    }

    // Keep the complete augmented network in memory for this process. Persistent
    // engine serialization remains disabled because it is not reliable on this path.
    builder->setMaxBatchSize(1);
    config->setMaxWorkspaceSize(kBuilderWorkspaceBytes);
    config->setFlag(infer1::BuilderFlag::kBF16);


    const char* output_stage = stages_ ? "Head stage" : "OpenRT engine";
    std::cout << "[ENGINE  ] Building " << output_stage << "..." << std::endl;
    const auto output_build_start = BuildClock::now();
    engine_ptr_ = std::shared_ptr<infer1::IEngine>(builder->buildEngineWithConfig(*network, *config));
    if (!engine_ptr_) {
        std::cerr << "Unable to build " << output_stage << "." << std::endl;
        return false;
    }
    reportBuildTime(output_stage, output_build_start);

    if (config->getFlag(infer1::BuilderFlag::kINT8)) {
        sample::user_visible_log("Since the model includes quantization layers, inference is performed with int8 precision.");
    }

    struct OutputBinding
    {
        std::string name;
        infer1::Dims dimensions;
        infer1::DataType data_type;
        std::size_t elements;
        int stride;
        int role;
    };
    std::vector<OutputBinding> outputs;

    // Record binding names, shapes, data types, and element counts for pipeline stages.
    for (int i = 0; i < engine_ptr_->getNbBindings(); i++) {
        if (engine_ptr_->bindingIsInput(i)) {
            if (!stages_ && (engine_ptr_->getBindingDataType(i) != input_data_type_ ||
                             input_name_ != engine_ptr_->getBindingName(i))) {
                std::cerr << "Unexpected YOLO11 input binding." << std::endl;
                return false;
            }
        }
        else {
            OutputBinding output{};
            output.name = engine_ptr_->getBindingName(i);
            output.dimensions = engine_ptr_->getBindingDimensions(i);
            output.data_type = engine_ptr_->getBindingDataType(i);
            output.elements = samplesCommon::volume(output.dimensions);
            if (output.name.find("stride_8_") != std::string::npos) output.stride = 8;
            if (output.name.find("stride_16_") != std::string::npos) output.stride = 16;
            if (output.name.find("stride_32_") != std::string::npos) output.stride = 32;
            if (output.name.find("_reg_") != std::string::npos) output.role = 1;
            if (output.name.find("_cls_") != std::string::npos) output.role = 2;
            outputs.push_back(output);
        }
    }
    if (outputs.size() != (planar_dfl_output ? 6U : 1U)) {
        std::cerr << "Unexpected YOLO11 output binding count." << std::endl;
        return false;
    }
    if (outputs.size() == 1U) {
        output_name_ = outputs.front().name;
        output_names_ = {output_name_};
        output_dimensions_ = outputs.front().dimensions;
        output_data_type_ = outputs.front().data_type;
        output_tensor_size_ = outputs.front().elements;
    }
    else {
        std::sort(outputs.begin(), outputs.end(), [](const OutputBinding& left,
                                                     const OutputBinding& right) {
            if (left.stride != right.stride) return left.stride < right.stride;
            return left.role < right.role;
        });
        std::size_t total_rows = 0U;
        std::size_t total_elements = 0U;
        output_data_type_ = outputs.front().data_type;
        for (std::size_t index = 0; index < outputs.size(); ++index) {
            const OutputBinding& output = outputs[index];
            const int expected_role = index % 2U == 0U ? 1 : 2;
            const int expected_channels = expected_role == 1 ? 64 : 80;
            const infer1::DataType expected_type = infer1::DataType::kBF;
            if (output.stride != strides[index / 2] || output.role != expected_role ||
                output.dimensions.nbDims != 2 ||
                output.dimensions.d[0] != expected_channels ||
                output.dimensions.d[1] != stride_rows(output.stride) ||
                output.data_type != expected_type) {
                std::cerr << "Invalid YOLO11 planar output: " << output.name << std::endl;
                return false;
            }
            if (index % 2U == 0U) total_rows += output.dimensions.d[1];
            else if (output.dimensions.d[1] != outputs[index - 1U].dimensions.d[1]) {
                return false;
            }
            total_elements += output.elements;
            output_names_.push_back(output.name);
        }
        output_dimensions_ = infer1::Dims{};
        output_dimensions_.nbDims = 2;
        output_dimensions_.d[0] = static_cast<int>(total_rows);
        output_dimensions_.d[1] = 144;
        output_tensor_size_ = total_elements;
        output_name_.clear();
    }

    // Allocate the device bindings, then connect the outputs of any preceding stages.
    buffer_ptr_ = std::make_shared<samplesCommon::RppBufferManager>(engine_ptr_);
    if (buffer_ptr_ == nullptr) {
        return false;
    }

    // Create the execution context used by enqueue().
    context_ptr_.reset(engine_ptr_->createExecutionContext());
    if (context_ptr_ == nullptr) return false;

    if (stages_ && !stages_->bindFinal(*engine_ptr_, buffer_ptr_->getDeviceBindings())) {
        std::cerr << "Invalid YOLO11 detection head inputs." << std::endl;
        return false;
    }
    return true;
}

void* RppInferEngine::getInputDeviceBuffer() const
{
    if (stages_) return stages_->input();
    return buffer_ptr_ ? buffer_ptr_->getDeviceBuffer(input_name_) : nullptr;
}

/**
 * @brief Return the device buffer associated with the model output binding.
 */
void* RppInferEngine::getOutputDeviceBuffer() const
{
    if (output_is_planar_dfl_) return nullptr;
    return buffer_ptr_ == nullptr ? nullptr : buffer_ptr_->getDeviceBuffer(output_name_);
}

std::vector<const void*> RppInferEngine::getPlanarDflOutputDeviceBuffers() const
{
    std::vector<const void*> outputs;
    if (!output_is_planar_dfl_ || buffer_ptr_ == nullptr) return outputs;
    if (output_names_.size() != 6U) return outputs;
    outputs.reserve(output_names_.size());
    for (const std::string& output_name : output_names_) {
        const void* output = buffer_ptr_->getDeviceBuffer(output_name);
        if (output == nullptr) return {};
        outputs.push_back(output);
    }
    return outputs;
}

bool RppInferEngine::enqueue(rtStream_t stream)
{
    if (!stream || !buffer_ptr_ || !context_ptr_) return false;
    if (stages_ && !stages_->enqueue(stream)) return false;
    return context_ptr_->enqueue(1, buffer_ptr_->getDeviceBindings().data(), stream, nullptr);
}
