#include "rpp_yolo11_attention_tile.h"

#include "logger.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace yolo11 {
namespace {

using namespace infer1;

constexpr int kQueriesPerTile = 96;
constexpr int kKeyAlignment = 32;
constexpr size_t kWordBytes = sizeof(uint16_t);
constexpr uint32_t kLinear = 1U << static_cast<unsigned>(TensorFormat::kLINEAR);
constexpr size_t kWriteGuard = 1U << 20;

template <typename T>
T& require(T* value)
{
    if (!value) throw std::runtime_error("Cannot construct the OpenRT attention tile");
    return *value;
}

ITensor& addInput(INetworkDefinition& graph, const char* name, int rows, int columns)
{
    auto& tensor = require(graph.addInput(name, DataType::kBF, Dims2(rows, columns)));
    tensor.setAllowedFormats(kLinear);
    return tensor;
}

ITensor& padKeys(INetworkDefinition& graph, ITensor& input, int rows, int padding,
                 const std::vector<float>& zeros)
{
    auto& zero = require(graph.addConstant(Dims2(rows, padding),
        Weights{DataType::kFLOAT, zeros.data(), static_cast<int64_t>(zeros.size())}));
    ITensor* parts[] = {&input, zero.getOutput(0)};
    auto& padded = require(graph.addConcatenation(parts, 2));
    padded.setAxis(1);
    return *padded.getOutput(0);
}

} // namespace

bool AttentionTile::build(const std::array<infer1::Dims, 3>& inputs,
                                      const infer1::Dims& output)
{
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    const auto& v = inputs[2];
    if (q.nbDims != 3 || k.nbDims != 3 || v.nbDims != 3 || output.nbDims != 3 ||
        q.d[0] <= 0 || q.d[1] <= 0 || q.d[2] <= 0 || v.d[1] <= 0 ||
        k.d[0] != q.d[0] || k.d[1] != q.d[2] || k.d[2] != q.d[1] ||
        v.d[0] != q.d[0] || v.d[2] != q.d[1] ||
        !std::equal(v.d, v.d + v.nbDims, output.d)) return false;
    heads_ = q.d[0];
    tokens_ = q.d[1];
    key_channels_ = q.d[2];
    value_channels_ = v.d[1];

    std::unique_ptr<IBuilder> builder{createInferBuilder(sample::gLogger.getLogger())};
    if (!builder) return false;
    builder->setConfigPtr(&config_);
    std::unique_ptr<INetworkDefinition> graph{builder->createNetwork()};
    std::unique_ptr<IBuilderConfig> options{builder->createBuilderConfig()};
    if (!graph || !options) return false;
    options->setFlag(BuilderFlag::kBF16);
    options->setMaxWorkspaceSize(size_t{1} << 30);
    builder->setMaxBatchSize(1);

    // Always materialize the padded K/V inputs. On already aligned token counts
    // OpenRT otherwise lowers the rank-2 matmul inputs to an invalid layout.
    const int keys = (tokens_ / kKeyAlignment + 1) * kKeyAlignment;
    const int padding = keys - tokens_;
    const std::vector<float> zero_k(size_t(key_channels_) * padding, 0.0f);
    const std::vector<float> zero_v(size_t(value_channels_) * padding, 0.0f);
    std::vector<float> mask(keys, 0.0f);
    std::fill(mask.begin() + tokens_, mask.end(), -10000.0f);

    const std::array<const char*, 4> names{"query", "key", "value", "context"};
    auto& query = addInput(*graph, names[0], kQueriesPerTile, key_channels_);
    auto& key = addInput(*graph, names[1], key_channels_, tokens_);
    auto& value = addInput(*graph, names[2], value_channels_, tokens_);
    auto& padded_key = padKeys(*graph, key, key_channels_, padding, zero_k);
    auto& padded_value = padKeys(*graph, value, value_channels_, padding, zero_v);
    auto& matmul = require(graph->addMatrixMultiply(query, MatrixOperation::kNONE,
                                                   padded_key, MatrixOperation::kNONE));
    auto* scores = matmul.getOutput(0);
    auto& key_mask = require(graph->addConstant(Dims2(1, keys),
        Weights{DataType::kFLOAT, mask.data(), keys}));
    auto& masked = require(graph->addElementWise(*scores, *key_mask.getOutput(0),
                                                 ElementWiseOperation::kSUM));
    scores = masked.getOutput(0);
    auto& probabilities = require(graph->addSoftMax(*scores));
    probabilities.setAxes(1U << 1);
    auto& transpose = require(graph->addShuffle(*probabilities.getOutput(0)));
    Permutation order{};
    order.order[0] = 1;
    order.order[1] = 0;
    transpose.setFirstTranspose(order);

    auto& context = require(graph->addMatrixMultiply(padded_value, MatrixOperation::kNONE,
                                                     *transpose.getOutput(0), MatrixOperation::kNONE));
    auto& identity = require(graph->addIdentity(*context.getOutput(0)));
    identity.setOutputType(0, DataType::kBF);
    auto* result = identity.getOutput(0);
    result->setType(DataType::kBF);
    result->setAllowedFormats(kLinear);
    result->setName(names[3]);
    graph->markOutput(*result);

    std::cout << "[ENGINE  ] Building reusable " << kQueriesPerTile
              << "-query OpenRT attention tile for " << heads_ << " heads of "
              << tokens_ << " tokens" << std::endl;
    engine_.reset(builder->buildEngineWithConfig(*graph, *options));
    if (!engine_ || engine_->getNbBindings() != int(names.size())) return false;
    const std::array<Dims2, 4> shapes{Dims2(kQueriesPerTile, key_channels_),
        Dims2(key_channels_, tokens_), Dims2(value_channels_, tokens_),
        Dims2(value_channels_, kQueriesPerTile)};
    bindings_.resize(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        const int index = engine_->getBindingIndex(names[i]);
        if (index < 0 || engine_->bindingIsInput(index) != (i != 3) ||
            engine_->getBindingDataType(index) != DataType::kBF ||
            engine_->getBindingFormat(index) != TensorFormat::kLINEAR) return false;
        const auto shape = engine_->getBindingDimensions(index);
        if (shape.nbDims != 2 || shape.d[0] != shapes[i].d[0] ||
            shape.d[1] != shapes[i].d[1]) return false;
        binding_indices_[i] = index;
    }
    query_.resize(kWriteGuard + kQueriesPerTile * key_channels_ * kWordBytes);
    result_.resize(kWriteGuard + kQueriesPerTile * value_channels_ * kWordBytes);
    bindings_[binding_indices_[0]] = query_.data();
    bindings_[binding_indices_[3]] = result_.data();
    return true;
}

bool AttentionTile::enqueue(const std::array<const void*, 3>& inputs,
                                        void* output, rtStream_t stream)
{
    if (!context_) context_.reset(engine_->createExecutionContext());
    if (!context_) return false;
    const auto* q = static_cast<const uint16_t*>(inputs[0]);
    const auto* k = static_cast<const uint16_t*>(inputs[1]);
    const auto* v = static_cast<const uint16_t*>(inputs[2]);
    auto* y = static_cast<uint16_t*>(output);
    auto* query = static_cast<uint16_t*>(query_.data());
    constexpr auto copy = rtMemcpyDeviceToDevice;
    const size_t pitch = size_t(tokens_) * kWordBytes;
    for (int head = 0; head < heads_; ++head) {
        const size_t key_base = size_t(head) * tokens_ * key_channels_;
        const size_t value_base = size_t(head) * tokens_ * value_channels_;
        bindings_[binding_indices_[1]] = const_cast<uint16_t*>(k + key_base);
        bindings_[binding_indices_[2]] = const_cast<uint16_t*>(v + value_base);
        for (int row = 0; row < tokens_; row += kQueriesPerTile) {
            const int rows = std::min(kQueriesPerTile, tokens_ - row);
            const size_t count = size_t(rows) * key_channels_;
            if (rtMemcpyAsync(query, q + key_base + size_t(row) * key_channels_,
                              count * kWordBytes, copy, stream) != rtSuccess) return false;
            if (rows != kQueriesPerTile &&
                rtMemsetAsync(query + count, 0, size_t(kQueriesPerTile - rows) *
                              key_channels_ * kWordBytes, stream) != rtSuccess) return false;
            if (!context_->enqueue(1, bindings_.data(), stream, nullptr) ||
                rtMemcpy2DAsync(y + value_base + row, pitch, result_.data(),
                               kQueriesPerTile * kWordBytes, rows * kWordBytes,
                               value_channels_, copy, stream) != rtSuccess) return false;
        }
        // Later enqueues use the same binding array with the next head's K and V.
        if (rtStreamSynchronize(stream) != rtSuccess) return false;
    }
    return true;
}

} // namespace yolo11
