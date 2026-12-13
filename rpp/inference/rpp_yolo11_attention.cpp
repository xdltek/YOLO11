#include "rpp_yolo11_attention.h"

#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>

namespace
{
infer1::Dims dims(std::initializer_list<int> values)
{
    infer1::Dims result{};
    result.nbDims = values.size();
    int i = 0;
    for (int value : values)
        result.d[i++] = value;
    return result;
}

} // namespace

void tileYolo11Attention(infer1::INetworkDefinition& network,
                         std::vector<std::vector<float>>& weights)
{
    using namespace infer1;
    const int original_count = network.getNbLayers();
    auto producer = [&](ITensor* tensor) -> ILayer* {
        for (int i = 0; i < original_count; ++i) {
            auto* layer = network.getLayer(i);
            for (int j = 0; j < layer->getNbOutputs(); ++j)
                if (layer->getOutput(j) == tensor)
                    return layer;
        }
        return nullptr;
    };
    auto reshape = [&](ITensor* input, Dims shape) -> ITensor* {
        auto* layer = network.addShuffle(*input);
        if (!layer)
            throw std::runtime_error("Cannot reshape attention tensor");
        layer->setReshapeDimensions(shape);
        return layer->getOutput(0);
    };
    auto slice = [&](ITensor* input, Dims start, Dims size) -> ITensor* {
        Dims stride{};
        stride.nbDims = start.nbDims;
        for (int i = 0; i < stride.nbDims; ++i)
            stride.d[i] = 1;
        auto* layer = network.addSlice(*input, start, size, stride);
        if (!layer)
            throw std::runtime_error("Cannot slice attention tensor");
        return layer->getOutput(0);
    };
    auto concat = [&](std::vector<ITensor*> inputs, int axis) -> ITensor* {
        auto* layer = network.addConcatenation(inputs.data(), inputs.size());
        if (!layer)
            throw std::runtime_error("Cannot join attention tiles");
        layer->setAxis(axis);
        return layer->getOutput(0);
    };
    auto pad = [&](ITensor* input, int rows, int columns, int extra_rows,
                   int extra_columns) -> ITensor* {
        if (extra_rows) {
            weights.emplace_back(extra_rows * columns, 0.0f);
            auto* zero = network.addConstant(
                dims({extra_rows, columns}),
                Weights{DataType::kFLOAT, weights.back().data(), int64_t(weights.back().size())});
            if (!zero)
                throw std::runtime_error("Cannot pad attention queries");
            input = concat({input, zero->getOutput(0)}, 0);
            rows += extra_rows;
        }
        if (extra_columns) {
            weights.emplace_back(rows * extra_columns, 0.0f);
            auto* zero = network.addConstant(
                dims({rows, extra_columns}),
                Weights{DataType::kFLOAT, weights.back().data(), int64_t(weights.back().size())});
            if (!zero)
                throw std::runtime_error("Cannot pad attention keys");
            input = concat({input, zero->getOutput(0)}, 1);
        }
        return input;
    };
    // Identify C2PSA by its QK -> softmax -> transpose -> V projection.
    // The detection head also has a softmax, fed by a reshape instead.
    int blocks = 0;
    for (int i = 0; i < original_count; ++i) {
        auto* soft = network.getLayer(i);
        if (soft->getType() != LayerType::kSOFTMAX || soft->getNbOutputs() != 1)
            continue;
        auto* qk = producer(soft->getInput(0));
        if (!qk || qk->getType() != LayerType::kMATRIX_MULTIPLY)
            continue;
        ILayer *transpose = nullptr, *context = nullptr;
        for (int j = 0; j < original_count; ++j) {
            auto* candidate = network.getLayer(j);
            if (candidate->getType() == LayerType::kSHUFFLE && candidate->getNbInputs() == 1 &&
                candidate->getInput(0) == soft->getOutput(0))
                transpose = candidate;
        }
        if (transpose)
            for (int j = 0; j < original_count; ++j) {
                auto* candidate = network.getLayer(j);
                if (candidate->getType() == LayerType::kMATRIX_MULTIPLY &&
                    candidate->getNbInputs() == 2 &&
                    candidate->getInput(1) == transpose->getOutput(0))
                    context = candidate;
            }
        if (qk->getNbInputs() != 2 || !context)
            throw std::runtime_error("Unexpected attention graph contract");
        auto *q = qk->getInput(0), *k = qk->getInput(1), *v = context->getInput(0);
        const auto qs = q->getDimensions(), ks = k->getDimensions(), vs = v->getDimensions();
        if (qs.nbDims != 3 || ks.nbDims != 3 || vs.nbDims != 3 || qs.d[0] <= 0 || qs.d[1] <= 0 ||
            qs.d[2] <= 0 || ks.d[0] != qs.d[0] || ks.d[1] != qs.d[2] || ks.d[2] != qs.d[1] ||
            vs.d[0] != qs.d[0] || vs.d[1] <= 0 || vs.d[2] != qs.d[1])
            throw std::runtime_error("Unsupported static attention dimensions");
        const int length = qs.d[1];
        const int key_channels = qs.d[2];
        const int value_channels = vs.d[1];
        // Split only queries. Each softmax retains all valid keys, including
        // those in the final partially aligned 32-element vector.
        constexpr int tile = 96;
        const int padded = ((length + 31) / 32) * 32;
        const int queries = ((length + tile - 1) / tile) * tile;
        weights.emplace_back(padded, 0.0f);
        for (int j = length; j < padded; ++j)
            weights.back()[j] = -10000.0f;
        const float* key_mask = weights.back().data();
        std::vector<ITensor*> heads;
        for (int h = 0; h < qs.d[0]; ++h) {
            auto* qh = reshape(slice(q, dims({h, 0, 0}), dims({1, length, key_channels})),
                               dims({length, key_channels}));
            auto* kh = reshape(slice(k, dims({h, 0, 0}), dims({1, key_channels, length})),
                               dims({key_channels, length}));
            auto* vh = reshape(slice(v, dims({h, 0, 0}), dims({1, value_channels, length})),
                               dims({value_channels, length}));
            qh = pad(qh, length, key_channels, queries - length, 0);
            kh = pad(kh, key_channels, length, 0, padded - length);
            vh = pad(vh, value_channels, length, 0, padded - length);
            std::vector<ITensor*> chunks;
            for (int start = 0; start < queries; start += tile) {
                // The current scheduler expects a constant node to have a
                // single consumer. Reuse its immutable payload, not its node.
                auto* mask = network.addConstant(dims({1, padded}),
                                                 Weights{DataType::kFLOAT, key_mask, padded});
                if (!mask)
                    throw std::runtime_error("Cannot create attention key mask");
                auto* query = slice(qh, dims({start, 0}), dims({tile, key_channels}));
                auto* scores = network.addMatrixMultiply(*query, MatrixOperation::kNONE, *kh,
                                                         MatrixOperation::kNONE);
                if (!scores)
                    throw std::runtime_error("Cannot project attention query tile");
                auto* masked = network.addElementWise(*scores->getOutput(0), *mask->getOutput(0),
                                                      ElementWiseOperation::kSUM);
                if (!masked)
                    throw std::runtime_error("Cannot mask padded attention keys");
                auto* probabilities = network.addSoftMax(*masked->getOutput(0));
                if (!probabilities)
                    throw std::runtime_error("Cannot normalize attention tile");
                probabilities->setAxes(1U << 1);
                auto* pt = network.addShuffle(*probabilities->getOutput(0));
                if (!pt)
                    throw std::runtime_error("Cannot transpose attention tile");
                Permutation order{};
                order.order[0] = 1;
                order.order[1] = 0;
                pt->setFirstTranspose(order);
                auto* result = network.addMatrixMultiply(*vh, MatrixOperation::kNONE,
                                                         *pt->getOutput(0), MatrixOperation::kNONE);
                if (!result)
                    throw std::runtime_error("Cannot reconstruct attention tile");
                chunks.push_back(result->getOutput(0));
            }
            auto* joined = concat(chunks, 1);
            heads.push_back(reshape(slice(joined, dims({0, 0}), dims({value_channels, length})),
                                    dims({1, value_channels, length})));
        }
        auto* result = heads.size() == 1 ? heads.front() : concat(heads, 0);
        const auto* original = context->getOutput(0);
        for (int j = 0; j < original_count; ++j) {
            auto* consumer = network.getLayer(j);
            for (int input = 0; input < consumer->getNbInputs(); ++input) {
                if (consumer->getInput(input) == original) {
                    consumer->setInput(input, *result);
                }
            }
        }
        ++blocks;
        std::cout << "[ENGINE  ] Streamed attention on RPP: " << qs.d[0] << " heads, " << tile
                  << "-query tiles" << std::endl;
    }
    if (blocks == 0) {
        throw std::runtime_error("Missing YOLO11 C2PSA attention subgraph");
    }
}
