#!/bin/bash
# ROS2 Docker Entrypoint Script
# This script sources the ROS2 environment and executes the command

set -e

# Source ROS2 environment
# Handle both standard ROS2 and dustynv Jetson image paths
if [ -f /opt/ros/humble/install/setup.bash ]; then
    source /opt/ros/humble/install/setup.bash
elif [ -f /opt/ros/humble/setup.bash ]; then
    source /opt/ros/humble/setup.bash
fi

# Source workspace if it exists
if [ -f /ros2_ws/install/setup.bash ]; then
    source /ros2_ws/install/setup.bash
fi

# Bind-mounted host caches keep host ownership. A previous root container
# can leave ./models unwritable for the non-root runtime user.
if [ -n "${HF_HOME:-}" ] && [ -e "${HF_HOME}" ] && [ ! -w "${HF_HOME}" ]; then
    echo "[DA3] ERROR: HF_HOME=${HF_HOME} is not writable by UID $(id -u)."
    echo "[DA3] On the host: mkdir -p models && sudo chown -R \$(id -u):\$(id -g) models"
fi

# TensorRT engine detection and optional on-demand building
# Set DA3_TENSORRT_AUTO=true to enable automatic engine building
if [ "${DA3_TENSORRT_AUTO:-false}" = "true" ]; then
    CACHE_ROOT="${XDG_CACHE_HOME:-${HOME:-/home/ros}/.cache}"
    ENGINE_DIR="${CACHE_ROOT}/tensorrt"
    ONNX_DIR="${CACHE_ROOT}/onnx"

    # Validate TensorRT is available at runtime
    echo "[TensorRT] Validating TensorRT availability..."
    if python3 -c "import tensorrt; print(f'TensorRT {tensorrt.__version__} available')" 2>/dev/null; then
        echo "[TensorRT] TensorRT validation successful"
    else
        echo "[TensorRT] WARNING: TensorRT import failed. Falling back to PyTorch."
        echo "[TensorRT] Ensure you're running on a JetPack 6.x system with nvidia-container-runtime."
    fi

    # Check if any .engine files exist
    if [ ! -d "$ENGINE_DIR" ] || [ -z "$(ls -A "$ENGINE_DIR"/*.engine 2>/dev/null)" ]; then
        echo "[TensorRT] No engines found in $ENGINE_DIR"
        echo "[TensorRT] Building TensorRT engine automatically..."

        # Ensure directories exist
        mkdir -p "$ENGINE_DIR" "$ONNX_DIR"

        # Run the build script with auto-detection
        if [ -f /app/scripts/build_tensorrt_engine.py ]; then
            python3 /app/scripts/build_tensorrt_engine.py \
                --auto \
                --output-dir "${CACHE_ROOT}" \
                || echo "[TensorRT] WARNING: Engine build failed, falling back to PyTorch"
        else
            echo "[TensorRT] WARNING: build_tensorrt_engine.py not found"
        fi
    else
        echo "[TensorRT] Found existing engines in $ENGINE_DIR:"
        ls -la "$ENGINE_DIR"/*.engine 2>/dev/null || true
    fi
fi

# Execute the command
exec "$@"
