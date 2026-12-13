#pragma once

#include "rpp_yolo11_attention_tile.h"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yolo11 {

struct StageOptions {
    infer1::DataType input_type = infer1::DataType::kBF;
    bool two_blocks = false;
    bool writeback_scratch = false;
    bool split_classifier = false;
};

class DetectionStages
{
public:
    bool build(const std::vector<char>& onnx_bytes, infer1::INetworkDefinition& head,
               const StageOptions& options);
    bool bindFinal(const infer1::IEngine& engine, std::vector<void*>& bindings);
    bool enqueue(rtStream_t stream);
    void* input() const { return input_; }

private:
    struct Copy {
        void* destination{};
        const void* source{};
        size_t bytes{};
    };
    struct Stage {
        std::shared_ptr<infer1::IEngine> engine;
        std::vector<samplesCommon::DeviceBuffer> owners;
        std::vector<void*> bindings;
        std::vector<Copy> copies;
        std::unique_ptr<infer1::IExecutionContext> context;
        std::array<const void*, 3> attention_inputs{};
        void* attention_output{};
    };
    struct Frontier {
        infer1::Dims shape;
        samplesCommon::DeviceBuffer storage;
    };

    static bool bindFrontier(const infer1::IEngine& engine, const std::string& name, Frontier& frontier,
                             std::vector<void*>& bindings);
    std::vector<std::unique_ptr<config::RppConfig>> configs_;
    std::map<std::string, Frontier> frontiers_;
    std::unique_ptr<AttentionTile> attention_;
    std::vector<Stage> stages_;
    std::vector<std::string> final_inputs_;
    std::string original_input_;
    infer1::Dims input_shape_{};
    void* input_{};
};

} // namespace yolo11
