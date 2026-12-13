/**
 * @file labels.h
 * @brief YOLO11 class label helpers.
 */
#ifndef XDLTEK_SAMPLES_YOLO11_LABELS_H
#define XDLTEK_SAMPLES_YOLO11_LABELS_H

#include <string>
#include <vector>

/**
 * @brief Return the COCO 80-class label table used by standard YOLO11 models.
 */
const std::vector<std::string>& coco80_class_labels();

/**
 * @brief Resolve a class id to display text for rendered detections.
 */
std::string detection_class_label(int class_id, const std::vector<std::string>& names);

#endif // XDLTEK_SAMPLES_YOLO11_LABELS_H
