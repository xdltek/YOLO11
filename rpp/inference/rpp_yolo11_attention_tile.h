#pragma once

#include "rpp_buffer_manager.h"

#include <array>
#include <memory>
#include <vector>

namespace yolo11 {

class AttentionTile
{
public:
    bool build(const std::array<infer1::Dims, 3>& inputs, const infer1::Dims& output);
    bool enqueue(const std::array<const void*, 3>& inputs, void* output, rtStream_t stream);

private:
    config::RppConfig config_;
    std::unique_ptr<infer1::IEngine> engine_;
    std::unique_ptr<infer1::IExecutionContext> context_;
    samplesCommon::DeviceBuffer query_;
    samplesCommon::DeviceBuffer result_;
    std::vector<void*> bindings_;
    std::array<int, 4> binding_indices_{};
    int heads_{}, tokens_{}, key_channels_{}, value_channels_{};
};

} // namespace yolo11
