/** @file parser_api.h
 *
 * @brief Helper for loading and parsing ONNX model files into an OpenRT network.
 * @author XDLTek Technologies
 * COPYRIGHT(c) 2020-2022 XDLTek Technologies.
 * ALL RIGHTS RESERVED
 *
 * This is Unpublished Proprietary Source Code of XDLTek Technologies
 */


#ifndef OPENRT_PARSER_API_H
#define OPENRT_PARSER_API_H

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "OnnxParser.h"
#include "logging.h"

// Retain the raw model only during construction. Each OpenRT parser owns its imported weights.
inline bool read_onnx_file(const std::string& filename, std::vector<char>& bytes)
{
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    const std::streamsize size = file.tellg();
    if (size <= 0 || static_cast<std::uintmax_t>(size) > bytes.max_size()) {
        sample::LOG_ERROR() << "Failed to open a nonempty ONNX file: " << filename << std::endl;
        return false;
    }
    bytes.resize(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), size)) {
        sample::LOG_ERROR() << "Failed to read ONNX file: " << filename << std::endl;
        return false;
    }
    return true;
}

inline bool parse_onnx_model(onnxparser::IParser& parser, const std::vector<char>& bytes)
{
    if (parser.parse(bytes.data(), bytes.size())) return true;
    for (int i = 0; i < parser.getNbErrors(); ++i) {
        if (const auto* error = parser.getError(i)) {
            sample::LOG_ERROR() << error->file() << ":" << error->line()
                                << " in " << error->func()
                                << " [" << static_cast<int>(error->code()) << "] "
                                << error->desc() << std::endl;
        }
    }
    return false;
}

#endif // OPENRT_PARSER_API_H
