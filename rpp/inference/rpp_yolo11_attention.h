#pragma once

#include <Infer.h>
#include <vector>

// Keep the generated constant weights alive through the OpenRT engine build.
void tileYolo11Attention(infer1::INetworkDefinition& network,
                         std::vector<std::vector<float>>& weights);
