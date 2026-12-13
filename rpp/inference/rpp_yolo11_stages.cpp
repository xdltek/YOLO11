#include "rpp_yolo11_stages.h"

#include "logger.h"
#include "parser_api.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace yolo11 {
namespace {

using namespace infer1;
constexpr size_t kMiB = 1024U * 1024U;
constexpr size_t kPartBudget = 8U * kMiB;
constexpr uint32_t kLinear = 1U << static_cast<unsigned>(TensorFormat::kLINEAR);

// Reserve a trailing write guard for SDK tile writeback, as each producer
// Slice owns an isolated allocation. Only the declared logical bytes are copied.
size_t guardedBytes(size_t bytes)
{
    return (1 + (bytes + kMiB - 1) / kMiB) * kMiB;
}

ITensor& findTensor(INetworkDefinition& graph, const std::string& name)
{
    for (int i = 0; i < graph.getNbLayers(); ++i) {
        auto* layer = graph.getLayer(i);
        for (int j = 0; j < layer->getNbOutputs(); ++j) {
            auto* tensor = layer->getOutput(j);
            if (tensor && tensor->getName() && name == tensor->getName()) return *tensor;
        }
    }
    throw std::runtime_error("Missing stage tensor " + name);
}

void encodeBf16(ILayer& layer)
{
    layer.setPrecision(DataType::kBF);
    layer.setOutputType(0, DataType::kBF);
    layer.getOutput(0)->setType(DataType::kBF);
    layer.getOutput(0)->setAllowedFormats(kLinear);
}

void substituteInput(INetworkDefinition& graph, const std::string& name)
{
    auto& tensor = findTensor(graph, name);
    const int count = graph.getNbLayers();
    auto* input = graph.addInput(("frontier_" + name).c_str(), DataType::kBF, tensor.getDimensions());
    if (!input) throw std::runtime_error("Cannot create frontier input " + name);
    input->setAllowedFormats(kLinear);
    auto* materialize = graph.addIdentity(*input);
    if (!materialize) throw std::runtime_error("Cannot materialize frontier " + name);
    materialize->setPrecision(DataType::kFLOAT);
    materialize->setOutputType(0, DataType::kFLOAT);
    materialize->getOutput(0)->setType(DataType::kFLOAT);
    auto* restore = graph.addIdentity(*materialize->getOutput(0));
    if (!restore) throw std::runtime_error("Cannot restore frontier layout " + name);
    encodeBf16(*restore);
    for (int i = 0; i < count; ++i) {
        auto* layer = graph.getLayer(i);
        for (int j = 0; j < layer->getNbInputs(); ++j)
            if (layer->getInput(j) == &tensor) layer->setInput(j, *restore->getOutput(0));
    }
}

struct Cut
{
    std::vector<std::string> outputs;
    std::vector<std::string> inputs;
    bool attention{};
};

std::vector<Cut> makeCuts(bool two_blocks, bool split_classifier)
{
    constexpr const char* b3 = "/model.3/act/Mul_output_0";
    constexpr const char* b4 = "/model.4/cv2/act/Mul_output_0";
    constexpr const char* b6 = "/model.6/cv2/act/Mul_output_0";
    constexpr const char* b9 = "/model.9/cv2/act/Mul_output_0";
    constexpr const char* b10 = "/model.10/cv2/act/Mul_output_0";
    constexpr const char* n13 = "/model.13/cv2/act/Mul_output_0";
    constexpr const char* n16 = "/model.16/cv2/act/Mul_output_0";
    constexpr const char* n19 = "/model.19/cv2/act/Mul_output_0";
    constexpr const char* n22 = "/model.22/cv2/act/Mul_output_0";
    std::vector<Cut> cuts{{{b3}, {}}, {{b4}, {b3}}, {{b6}, {b4}}, {{b9}, {b6}}};
    const std::string first = "/model.10/m/m.0";
    const std::string second = "/model.10/m/m.1";
    const auto projections = [](const std::string& block) -> std::vector<std::string> {
        return {block + "/attn/Transpose_output_0", block + "/attn/Split_output_1",
                block + "/attn/Split_output_2"};
    };
    const auto qkv0 = projections(first);
    const auto context0 = first + "/attn/MatMul_1_output_0";
    cuts.push_back({qkv0, {b9}});
    cuts.push_back({{context0}, qkv0, true});
    // The V plane is also needed by the positional encoding outside attention.
    if (two_blocks) {
        const auto qkv1 = projections(second);
        const auto context1 = second + "/attn/MatMul_1_output_0";
        const auto residual = first + "/Add_1_output_0";
        cuts.insert(cuts.end(), {
            {{residual}, {b9, qkv0[2], context0}},
            {qkv1, {residual}}, {{context1}, qkv1, true},
            {{b10}, {b9, residual, qkv1[2], context1}},
        });
    } else {
        cuts.push_back({{b10}, {b9, qkv0[2], context0}});
    }
    // Keep every neck skip edge explicit across the cuts.
    cuts.insert(cuts.end(), {
        {{n13}, {b6, b10}}, {{n16}, {b4, n13}}, {{n19}, {n13, n16}}, {{n22}, {b10, n19}},
    });
    if (split_classifier) {
        constexpr const char* coarse_classes = "/model.23/cv3.2/cv3.2.2/Conv_output_0";
        cuts.push_back({{coarse_classes}, {n22}});
        cuts.push_back({{}, {n16, n19, n22, coarse_classes}});
    } else {
        cuts.push_back({{}, {n16, n19, n22}});
    }
    return cuts;
}

struct Part {
    std::string name;
    size_t bytes;
    void* destination;
};

void exportFrontier(INetworkDefinition& graph, ITensor& tensor, void* storage,
                    size_t output_index, bool use_writeback_scratch, std::vector<Part>& result)
{
    const auto shape = tensor.getDimensions();
    if (shape.nbDims != 3 || shape.d[0] <= 0 || shape.d[1] <= 0 || shape.d[2] <= 0)
        throw std::runtime_error("Expected a static CHW stage frontier");
    const size_t channel_bytes = size_t(shape.d[1]) * shape.d[2] * sizeof(uint16_t);
    if (channel_bytes > kPartBudget) throw std::runtime_error("One stage channel exceeds its binding budget");
    int parts = 1;
    while (shape.d[0] % parts || size_t(shape.d[0] / parts) * channel_bytes > kPartBudget) ++parts;
    const int channels = shape.d[0] / parts;
    const std::string prefix = output_index ? "stage_slice_" + std::to_string(output_index) + "_" : "stage_slice_";
    // Wide tiled engines can leave rows unwritten in their first SDK output
    // slot. Give that slot its own allocation and forward only the real slices.
    for (int n = use_writeback_scratch ? -1 : 0; n < parts; ++n) {
        Dims start{}, strides{}, size = shape;
        start.nbDims = strides.nbDims = shape.nbDims;
        std::fill_n(strides.d, strides.nbDims, 1);
        start.d[0] = n < 0 ? 0 : n * channels;
        size.d[0] = n < 0 ? 1 : channels;
        auto* slice = graph.addSlice(tensor, start, size, strides);
        if (!slice) throw std::runtime_error("Cannot construct frontier slice");
        encodeBf16(*slice);
        const std::string name = prefix + std::to_string(n + 1);
        slice->getOutput(0)->setName(name.c_str());
        graph.markOutput(*slice->getOutput(0));
        void* destination = n < 0 ? nullptr : static_cast<unsigned char*>(storage) + size_t(start.d[0]) * channel_bytes;
        result.push_back({name, size_t(size.d[0]) * channel_bytes, destination});
    }
}

} // namespace

bool DetectionStages::build(const std::vector<char>& onnx_bytes, INetworkDefinition& head,
                            const StageOptions& options)
{
    std::array<Dims, 3> tile_shapes{};
    for (const auto& cut : makeCuts(options.two_blocks, options.split_classifier)) {
        if (cut.outputs.empty()) {
            final_inputs_ = cut.inputs;
            for (const auto& source : cut.inputs) substituteInput(head, source);
            return true;
        }
        Stage stage;
        if (cut.attention) {
            std::array<Dims, 3> shapes{};
            for (size_t i = 0; i < shapes.size(); ++i) {
                const auto& input = frontiers_.at(cut.inputs[i]);
                shapes[i] = input.shape;
                stage.attention_inputs[i] = input.storage.data();
            }
            const auto shape = shapes[2];
            const size_t bytes = samplesCommon::volume(shape) * sizeof(uint16_t);
            auto& output = frontiers_.emplace(cut.outputs.front(), Frontier{shape,
                samplesCommon::DeviceBuffer(guardedBytes(bytes))}).first->second;
            if (!attention_) {
                attention_ = std::make_unique<AttentionTile>();
                if (!attention_->build(shapes, shape)) return false;
                tile_shapes = shapes;
            } else {
                for (size_t i = 0; i < shapes.size(); ++i)
                    if (shapes[i].nbDims != tile_shapes[i].nbDims ||
                        !std::equal(shapes[i].d, shapes[i].d + shapes[i].nbDims, tile_shapes[i].d)) return false;
            }
            stage.attention_output = output.storage.data();
            stages_.push_back(std::move(stage));
            continue;
        }
        std::unique_ptr<IBuilder> builder{createInferBuilder(sample::gLogger.getLogger())};
        if (!builder) return false;
        // The SDK borrows this configuration for the engine and all of its
        // contexts. Give each stage its own lifetime, independent of its builder.
        configs_.push_back(std::make_unique<config::RppConfig>());
        builder->setConfigPtr(configs_.back().get());
        std::unique_ptr<INetworkDefinition> graph{builder->createNetwork()};
        std::unique_ptr<IBuilderConfig> config{builder->createBuilderConfig()};
        if (!graph || !config) return false;
        std::unique_ptr<onnxparser::IParser> parser{onnxparser::createParser(*graph, sample::gLogger.getLogger())};
        if (!parser || !parse_onnx_model(*parser, onnx_bytes)) return false;
        auto* old_input = graph->getInput(0);
        if (stages_.empty()) {
            if (options.input_type == DataType::kBF) {
                old_input->setType(DataType::kBF);
                old_input->setAllowedFormats(kLinear);
            }
            original_input_ = old_input->getName();
            input_shape_ = old_input->getDimensions();
        }
        for (const auto& source : cut.inputs) substituteInput(*graph, source);

        std::vector<Part> parts;
        while (graph->getNbOutputs()) graph->unmarkOutput(*graph->getOutput(0));
        for (size_t i = 0; i < cut.outputs.size(); ++i) {
            const auto& output_name = cut.outputs[i];
            auto& output = findTensor(*graph, output_name);
            const auto shape = output.getDimensions();
            if (shape.nbDims != 3 || shape.d[0] <= 0 || shape.d[1] <= 0 || shape.d[2] <= 0) return false;
            const size_t bytes = samplesCommon::volume(shape) * sizeof(uint16_t);
            auto& frontier = frontiers_.emplace(output_name, Frontier{shape,
                samplesCommon::DeviceBuffer(guardedBytes(bytes))}).first->second;
            exportFrontier(*graph, output, frontier.storage.data(), i, options.writeback_scratch && i == 0, parts);
        }
        config->setMaxWorkspaceSize(size_t{1} << 30);
        config->setFlag(BuilderFlag::kBF16);
        builder->setMaxBatchSize(1);
        std::cout << "[ENGINE  ] Building SRAM stage " << stages_.size() << " "
                  << cut.outputs.front() << std::endl;
        std::shared_ptr<IEngine> engine{builder->buildEngineWithConfig(*graph, *config)};
        if (!engine) return false;
        stage.engine = std::move(engine);
        stage.bindings.resize(stage.engine->getNbBindings());
        if (stages_.empty()) {
            const int i = stage.engine->getBindingIndex(original_input_.c_str());
            const auto input_type = options.input_type;
            if (i < 0 || stage.engine->getBindingDataType(i) != input_type) return false;
            const size_t bytes = samplesCommon::volume(input_shape_) * samplesCommon::getElementSize(input_type);
            stage.owners.emplace_back(guardedBytes(bytes));
            input_ = stage.owners.back().data();
        }
        const int original = stage.engine->getBindingIndex(original_input_.c_str());
        if (original >= 0) {
            if (!stage.engine->bindingIsInput(original)) return false;
            stage.bindings[size_t(original)] = input_;
        }
        for (const auto& source : cut.inputs) {
            if (!bindFrontier(*stage.engine, source, frontiers_.at(source), stage.bindings)) return false;
        }
        for (const auto& part : parts) {
            const int i = stage.engine->getBindingIndex(part.name.c_str());
            if (i < 0 || stage.engine->bindingIsInput(i) ||
                stage.engine->getBindingDataType(i) != DataType::kBF ||
                stage.engine->getBindingFormat(i) != TensorFormat::kLINEAR ||
                samplesCommon::volume(stage.engine->getBindingDimensions(i)) *
                    sizeof(uint16_t) != part.bytes) return false;
            stage.owners.emplace_back(guardedBytes(part.bytes));
            stage.bindings[size_t(i)] = stage.owners.back().data();
            if (part.destination)
                stage.copies.push_back({part.destination, stage.owners.back().data(), part.bytes});
        }
        if (std::find(stage.bindings.begin(), stage.bindings.end(), nullptr) != stage.bindings.end()) return false;
        stages_.push_back(std::move(stage));
        std::cout << "[ENGINE  ] SRAM stage ready" << std::endl;
    }
    return false;
}

bool DetectionStages::bindFrontier(const infer1::IEngine& engine, const std::string& name, Frontier& frontier,
                                      std::vector<void*>& bindings)
{
    const int index = engine.getBindingIndex(("frontier_" + name).c_str());
    if (index < 0 || !engine.bindingIsInput(index) ||
        engine.getBindingDataType(index) != infer1::DataType::kBF ||
        engine.getBindingFormat(index) != infer1::TensorFormat::kLINEAR) return false;
    const auto shape = engine.getBindingDimensions(index);
    if (shape.nbDims != frontier.shape.nbDims ||
        !std::equal(shape.d, shape.d + shape.nbDims, frontier.shape.d)) return false;
    bindings[size_t(index)] = frontier.storage.data();
    return true;
}

bool DetectionStages::bindFinal(const infer1::IEngine& engine, std::vector<void*>& bindings)
{
    for (const auto& source : final_inputs_) {
        if (!bindFrontier(engine, source, frontiers_.at(source), bindings)) return false;
    }
    const int original = engine.getBindingIndex(original_input_.c_str());
    if (original >= 0) {
        if (!engine.bindingIsInput(original)) return false;
        bindings[size_t(original)] = input_;
    }
    return true;
}

bool DetectionStages::enqueue(rtStream_t stream)
{
    for (size_t i = 0; i < stages_.size(); ++i) {
        auto& stage = stages_[i];
        if (stage.attention_output) {
            if (!attention_->enqueue(stage.attention_inputs, stage.attention_output, stream)) {
                std::cerr << "[ENGINE  ] Attention tiles failed in SRAM stage " << i << std::endl;
                return false;
            }
            continue;
        }
        if (!stage.context) stage.context.reset(stage.engine->createExecutionContext());
        if (!stage.context || !stage.context->enqueue(1, stage.bindings.data(), stream, nullptr)) {
            std::cerr << "[ENGINE  ] Enqueue failed in SRAM stage " << i << std::endl;
            return false;
        }
        for (const auto& copy : stage.copies) {
            if (rtMemcpyAsync(copy.destination, copy.source, copy.bytes,
                              rtMemcpyDeviceToDevice, stream) != rtSuccess) return false;
        }
        // The next OpenRT context can reuse device SRAM after this stage
        // and the same-stream DDR frontier copies have completed.
        if (rtStreamSynchronize(stream) != rtSuccess) {
            std::cerr << "[ENGINE  ] Wait failed in SRAM stage " << i << std::endl;
            return false;
        }
    }
    return true;
}

} // namespace yolo11
