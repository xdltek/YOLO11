#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model=""
build_dir="build"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model)
            model="${2:?Provide an ONNX model path}"
            shift 2
            ;;
        -b|--build-dir)
            build_dir="${2:?Provide a build directory}"
            shift 2
            ;;
        -h|--help)
            echo "Usage: scripts/test.sh --model PATH [--build-dir DIR]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${model}" ]]; then
    echo "Usage: scripts/test.sh --model PATH [--build-dir DIR]" >&2
    exit 1
fi

# Fresh outputs prevent a prior successful run from satisfying the smoke test.
result_dir="$(mktemp -d)"
trap 'rm -rf -- "${result_dir}"' EXIT
for demo in rgb yuv; do
    output="${result_dir}/${demo}.jpg"
    log="${result_dir}/${demo}.log"
    YOLO_COLOR=never "${script_dir}/run.sh" --model "${model}" --build-dir "${build_dir}" \
        --demo "${demo}" --output "${output}" | tee "${log}"
    # Both bundled COCO samples have detections. A JPEG alone can be an empty overlay.
    if [[ ! -s "${output}" ]] || ! grep -qF "[DETECT  ] ${demo}," "${log}"; then
        echo "Expected detections and a rendered image for the ${demo} sample." >&2
        exit 1
    fi
done
echo "YOLO11 RGB and I420 smoke test passed."
