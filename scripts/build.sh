#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CMAKE_GENERATOR_NAME="Unix Makefiles"

show_help() {
    cat <<'EOF'
Usage: scripts/build.sh [options]

Options:
  -b, --build-dir DIR   Build directory. Default: build
      --perf            Enable YOLO_ENABLE_RPP_PERF.
  -h, --help            Show this help message.
EOF
}

resolve_repo_path() {
    local path="$1"
    if [[ "${path}" == /* ]]; then
        readlink -m "${path}"
    else
        readlink -m "${ROOT_DIR}/${path}"
    fi
}

build_dir="build"
enable_perf="OFF"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--build-dir)
            build_dir="$2"
            shift 2
            ;;
        --perf)
            enable_perf="ON"
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            show_help >&2
            exit 1
            ;;
    esac
done

build_dir="$(resolve_repo_path "${build_dir}")"
cmake -S "${ROOT_DIR}" -B "${build_dir}" -G "${CMAKE_GENERATOR_NAME}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DYOLO_ENABLE_RPP_PERF="${enable_perf}"
cmake --build "${build_dir}" -j"$(nproc)"
