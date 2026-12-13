/**
 * @file visualization.cpp
 * @brief YOLO11 visualization helpers.
 */
#include "visualization.h"

#include "labels.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>

namespace
{
/**
 * @brief Return the fixed palette used when drawing detection boxes.
 */
const std::vector<cv::Scalar>& detection_colors()
{
    static const std::vector<cv::Scalar> kColors = {
        cv::Scalar(255, 255, 0),
        cv::Scalar(0, 255, 0),
        cv::Scalar(0, 255, 255),
        cv::Scalar(255, 0, 0),
    };
    return kColors;
}
}

/**
 * @brief Draw detection boxes and labels onto an image.
 */
void draw_detections(cv::Mat& image, const std::vector<Detection>& detections, const std::vector<std::string>& class_names)
{
    const auto& colors = detection_colors();

    const cv::Rect frame(0, 0, image.cols, image.rows);
    const auto color_for = [&](int id) {
        return colors[static_cast<size_t>(std::max(0, id)) % colors.size()];
    };
    // Draw outlines first so they cannot cross previously rendered text.
    for (const auto& detection : detections) {
        const auto box = detection.box & frame;
        if (!box.empty()) cv::rectangle(image, box, color_for(detection.class_id), 2, cv::LINE_AA);
    }

    std::vector<cv::Rect> labels;
    constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double scale = 0.45;
    constexpr int padding = 3;
    for (const auto& detection : detections) {
        const auto box = detection.box & frame;
        if (box.empty()) continue;
        const auto label = detection_class_label(detection.class_id, class_names) +
                           cv::format(" %.2f", detection.confidence);
        int baseline = 0;
        const auto size = cv::getTextSize(label, font, scale, 1, &baseline);
        const int width = size.width + 2 * padding;
        const int height = size.height + baseline + 2 * padding;
        const int x = std::min(box.x, std::max(0, image.cols - width));
        const int top = box.y >= height ? box.y - height : box.y;
        cv::Rect tag(x, std::min(top, std::max(0, image.rows - height)), width, height);
        // Move the label vertically if an adjacent detection already uses this spot.
        for (int y : {box.y - height, box.y, box.br().y - height, box.br().y}) {
            const cv::Rect candidate(x, y, width, height);
            if ((candidate & frame) != candidate) continue;
            if (std::none_of(labels.begin(), labels.end(),
                             [&](const cv::Rect& other) { return !(candidate & other).empty(); })) {
                tag = candidate;
                break;
            }
        }
        labels.push_back(tag);
        cv::rectangle(image, tag, color_for(detection.class_id), cv::FILLED);
        cv::putText(image, label, tag.tl() + cv::Point(padding, padding + size.height),
                    font, scale, cv::Scalar::all(0), 1, cv::LINE_AA);
    }
}

/**
 * @brief Save a visualization image to disk using OpenCV image codecs.
 */
bool save_detection_image(const std::string& output_path, const cv::Mat& image)
{
    return cv::imwrite(output_path, image);
}
