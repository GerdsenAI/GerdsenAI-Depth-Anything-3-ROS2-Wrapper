# Depth Anything 3 ROS2 Wrapper - Docker Image
# Multi-stage build for optimized image size
# Supports CPU, CUDA (x86), and Jetson ARM64 builds

# Build arguments
ARG ROS_DISTRO=humble
ARG CUDA_VERSION=12.2.0
ARG UBUNTU_VERSION=22.04
ARG L4T_VERSION=r36.4.0
ARG BUILD_TYPE=base

# Model selection arguments (used by setup_models.py)
ARG INSTALL_MODELS=""
ARG DOWNLOAD_MODELS_AT_BUILD=false

# TensorRT configuration (Jetson only)
# Set BUILD_TENSORRT=true to build TensorRT engine at image build time
ARG BUILD_TENSORRT=false
ARG TENSORRT_MODEL=da3-small
ARG TENSORRT_PRECISION=fp16
ARG TENSORRT_RESOLUTION=0

# ==============================================================================
# Stage 1: Base image with ROS2 Humble
# ==============================================================================
FROM osrf/ros:${ROS_DISTRO}-desktop AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-opencv \
    git \
    wget \
    curl \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Install ROS2 dependencies
RUN apt-get update && apt-get install -y \
    ros-${ROS_DISTRO}-cv-bridge \
    ros-${ROS_DISTRO}-image-transport \
    ros-${ROS_DISTRO}-vision-opencv \
    ros-${ROS_DISTRO}-v4l2-camera \
    && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# Stage 2: CUDA-enabled image (for GPU support)
# ==============================================================================
FROM nvidia/cuda:${CUDA_VERSION}-cudnn8-runtime-ubuntu${UBUNTU_VERSION} AS cuda-base

# Copy ROS2 from base stage
COPY --from=base /opt/ros /opt/ros
COPY --from=base /usr/bin/python3 /usr/bin/python3
COPY --from=base /usr/lib/python3 /usr/lib/python3

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-opencv \
    git \
    wget \
    curl \
    vim \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install ROS2 dependencies
RUN apt-get update && apt-get install -y \
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    ros-humble-vision-opencv \
    ros-humble-v4l2-camera \
    && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# Stage 2b: Jetson ARM64 image (for NVIDIA Jetson devices)
# Uses dusty-nv's jetson-containers (public, no NGC auth required)
# https://github.com/dusty-nv/jetson-containers
#
# IMPORTANT: OpenCV Conflict Resolution
# --------------------------------------
# The dustynv base images include OpenCV with CUDA support:
#   - L4T r36.2.0: OpenCV 4.8.1
#   - L4T r36.4.0: OpenCV 4.10.0
# ROS Humble apt packages (ros-humble-cv-bridge, ros-humble-vision-opencv) depend on
# Ubuntu's OpenCV 4.5.4, which conflicts with the pre-installed version.
#
# Solution: Build cv_bridge and image_geometry from source against the installed OpenCV.
# This preserves CUDA acceleration while providing ROS2 compatibility.
# ==============================================================================
# NOTE: humble-pytorch variant doesn't exist for r36.x - use humble-desktop instead
FROM dustynv/ros:humble-desktop-l4t-${L4T_VERSION} AS jetson-base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Refresh ROS GPG key (may be expired in base image)
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /tmp/ros.key \
    && gpg --batch --yes --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg /tmp/ros.key \
    && rm /tmp/ros.key

# Verify OpenCV 4.x is present (critical check - build will fail if missing)
# Supported: 4.5.x (apt), 4.8.x (L4T r36.2), 4.10.x (L4T r36.4)
RUN echo "=== Checking pre-installed OpenCV ===" && \
    pkg-config --modversion opencv4 && \
    OPENCV_VERSION=$(pkg-config --modversion opencv4) && \
    echo "Found OpenCV version: $OPENCV_VERSION" && \
    case "$OPENCV_VERSION" in \
    4.10.*) echo "OpenCV 4.10.x detected (L4T r36.4) - proceeding with source build of cv_bridge" ;; \
    4.8.*) echo "OpenCV 4.8.x detected (L4T r36.2) - proceeding with source build of cv_bridge" ;; \
    4.5.*) echo "WARNING: OpenCV 4.5.x detected - apt packages should work, but we'll build from source anyway" ;; \
    *) echo "ERROR: Unexpected OpenCV version: $OPENCV_VERSION" && exit 1 ;; \
    esac

# Install system dependencies
# NOTE: Do NOT install python3-opencv - use pre-installed CUDA-enabled version
# NOTE: python3-dev is required for pycuda compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Install ROS2 build dependencies
# NOTE: Do NOT install ros-humble-cv-bridge or ros-humble-vision-opencv via apt
#       These packages have hard dependencies on libopencv-*-dev 4.5.4 which
#       conflicts with the pre-installed opencv-dev 4.8.1 package.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-sensor-msgs \
    ros-humble-std-msgs \
    ros-humble-geometry-msgs \
    ros-humble-ament-cmake \
    ros-humble-ament-cmake-auto \
    ros-humble-rclcpp \
    ros-humble-rclpy \
    ros-humble-pluginlib \
    ros-humble-message-filters \
    python3-colcon-common-extensions \
    libboost-python-dev \
    && rm -rf /var/lib/apt/lists/*

# Build cv_bridge and image_geometry from source against existing OpenCV 4.8.1
WORKDIR /tmp/ros_build
RUN echo "=== Building cv_bridge from source ===" && \
    git clone --depth 1 -b humble https://github.com/ros-perception/vision_opencv.git && \
    cd vision_opencv && \
    echo "Cloned vision_opencv repository" && \
    ls -la

RUN /bin/bash -c '\
    set -e; \
    source /opt/ros/humble/setup.bash; \
    echo "=== Starting colcon build ==="; \
    cd /tmp/ros_build; \
    colcon build \
    --packages-select cv_bridge image_geometry \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    --event-handlers console_direct+; \
    echo "=== Build completed successfully ==="; \
    ls -la install/; \
    '

# Install built packages to /opt/ros/humble
# Structure: install/<pkg>/lib, install/<pkg>/share, install/<pkg>/local/lib/python3.10/...
RUN echo "=== Installing cv_bridge to /opt/ros/humble ===" && \
    # Copy shared libraries
    cp -r /tmp/ros_build/install/cv_bridge/lib/*.so* /opt/ros/humble/lib/ 2>/dev/null || true && \
    cp -r /tmp/ros_build/install/image_geometry/lib/*.so* /opt/ros/humble/lib/ 2>/dev/null || true && \
    # Copy Python packages to site-packages
    cp -r /tmp/ros_build/install/cv_bridge/local/lib/python3.10/dist-packages/* \
    /opt/ros/humble/lib/python3.10/site-packages/ 2>/dev/null || true && \
    cp -r /tmp/ros_build/install/image_geometry/local/lib/python3.10/dist-packages/* \
    /opt/ros/humble/lib/python3.10/site-packages/ 2>/dev/null || true && \
    # Copy CMake/share files
    cp -r /tmp/ros_build/install/cv_bridge/share/* /opt/ros/humble/share/ 2>/dev/null || true && \
    cp -r /tmp/ros_build/install/image_geometry/share/* /opt/ros/humble/share/ 2>/dev/null || true && \
    # Copy include files
    cp -r /tmp/ros_build/install/cv_bridge/include/* /opt/ros/humble/include/ 2>/dev/null || true && \
    cp -r /tmp/ros_build/install/image_geometry/include/* /opt/ros/humble/include/ 2>/dev/null || true && \
    echo "=== Installation complete ===" && \
    rm -rf /tmp/ros_build

# Install image_transport AFTER cv_bridge is available
# This should now work since cv_bridge is built and available
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-image-transport \
    && rm -rf /var/lib/apt/lists/* \
    || echo "WARNING: ros-humble-image-transport install had issues, may need source build"

# Verify cv_bridge is importable
RUN /bin/bash -c '\
    source /opt/ros/humble/setup.bash; \
    python3 -c "import cv_bridge; print(\"cv_bridge import successful\")" || \
    echo "WARNING: cv_bridge Python import failed - check PYTHONPATH"; \
    '

WORKDIR /

# ==============================================================================
# Stage 3: Build stage (installs Python dependencies)
# ==============================================================================
FROM ${BUILD_TYPE} AS builder

ARG BUILD_TYPE

# IMPORTANT: Override dustynv's pip configuration that points to unreliable jetson.webredirect.org
# The base image sets PIP_INDEX_URL env var, so we must override it
ENV PIP_INDEX_URL=https://pypi.org/simple/
RUN rm -f /etc/pip.conf /root/.config/pip/pip.conf 2>/dev/null || true

# Set working directory
WORKDIR /tmp/build

# Copy requirements
COPY requirements.txt .

# Upgrade pip (uses PyPI now that pip.conf is removed)
RUN pip3 install --upgrade pip setuptools wheel

# Install system libraries required by PyTorch on Jetson
RUN if [ "$BUILD_TYPE" = "jetson-base" ]; then \
    apt-get update && apt-get install -y --no-install-recommends \
    libopenmpi3 libopenmpi-dev \
    libopenblas0 libopenblas-dev && \
    rm -rf /var/lib/apt/lists/*; \
    fi

# Install PyTorch based on build type
# For Jetson: Use NVIDIA wheels which require runtime CUDA/cuDNN libs (stub libs at build time)
RUN if [ "$BUILD_TYPE" = "cuda-base" ]; then \
    pip3 install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu121; \
    elif [ "$BUILD_TYPE" = "jetson-base" ]; then \
    # L4T r36.4.0 ships with CUDA 12.6 and cuDNN 9.x
    # Download PyTorch wheel from NVIDIA (JetPack 6.2 / L4T r36.4.0)
    # Note: PyTorch 2.3.0 wheel is compatible with both r36.2.0 and r36.4.0
    # pip.conf removed at builder stage start, so this uses PyPI
    pip3 install --no-cache-dir filelock typing-extensions sympy networkx jinja2 fsspec && \
    wget -q -O /tmp/torch-2.3.0-cp310-cp310-linux_aarch64.whl \
    "https://nvidia.box.com/shared/static/mp164asf3sceb570wvjsrezk1p4ftj8t.whl" && \
    pip3 install --no-cache-dir /tmp/torch-2.3.0-cp310-cp310-linux_aarch64.whl && \
    rm /tmp/torch-2.3.0-cp310-cp310-linux_aarch64.whl; \
    else \
    pip3 install torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu \
    --ignore-installed sympy; \
    fi

# For Jetson: Skip torchvision source build - not needed for host-container TRT architecture
# TensorRT inference runs on HOST (not in container), so container only needs basic vision ops
# Install CPU-only torchvision from PyPI (sufficient for ROS2 image handling)
RUN if [ "$BUILD_TYPE" = "jetson-base" ]; then \
    pip3 install --no-cache-dir torchvision --no-deps && \
    pip3 install --no-cache-dir pillow; \
    fi

# NOTE: PyTorch import verification deferred to runtime
# NVIDIA base images use stub libraries during Docker build
# torch.cuda.is_available() only works at runtime with GPU access

# Install other Python dependencies
# --ignore-installed needed for sympy on Jetson (distutils-installed, cannot uninstall)
RUN pip3 install --no-cache-dir --ignore-installed \
    "transformers>=4.35.0" \
    "huggingface-hub>=0.19.0" \
    "opencv-python>=4.8.0" \
    "pillow>=10.0.0" \
    "numpy>=1.24.0,<2.0" \
    "timm>=0.9.0" \
    "safetensors>=0.4.0"

# Install Depth Anything 3
# NOTE: Installing with --no-deps because pycolmap/open3d don't have ARM64 wheels.
# We manually install only the inference-required dependencies above.
RUN pip3 install --no-cache-dir --no-deps \
    git+https://github.com/ByteDance-Seed/Depth-Anything-3.git && \
    pip3 install --no-cache-dir einops addict omegaconf imageio moviepy==1.0.3 \
    plyfile scipy trimesh matplotlib

# Install TensorRT dependencies (Jetson only)
# pycuda is required for TensorRT native inference
# huggingface_hub is required for downloading ONNX models
# onnxruntime-gpu must be installed from Jetson Zoo (no ARM64 wheels on PyPI)
RUN if [ "$BUILD_TYPE" = "jetson-base" ]; then \
    pip3 install --no-cache-dir pycuda huggingface_hub && \
    wget -q -O /tmp/onnxruntime_gpu-1.19.0-cp310-cp310-linux_aarch64.whl \
    "https://nvidia.box.com/shared/static/6l0u97rj80ifwkk8rqbzj1try89fk26z.whl" && \
    pip3 install --no-cache-dir /tmp/onnxruntime_gpu-1.19.0-cp310-cp310-linux_aarch64.whl && \
    rm /tmp/onnxruntime_gpu-1.19.0-cp310-cp310-linux_aarch64.whl && \
    echo "TensorRT Python dependencies installed"; \
    fi

# Verify TensorRT dependencies are installed (Jetson only)
# NOTE: Full TensorRT verification requires runtime GPU access, so we only verify
# that pycuda and onnxruntime-gpu were installed. TensorRT import will be verified at container runtime.
RUN if [ "$BUILD_TYPE" = "jetson-base" ]; then \
    python3 -c "import pycuda; print('pycuda installed')" && \
    python3 -c "import onnxruntime; print('onnxruntime-gpu installed')" && \
    echo "TensorRT verification deferred to runtime (requires GPU access)"; \
    fi

# ==============================================================================
# Stage 4: Final runtime image
# ==============================================================================
FROM ${BUILD_TYPE} AS runtime

ARG BUILD_TYPE

# Copy Python packages from builder
COPY --from=builder /usr/local/lib/python3.10/dist-packages \
    /usr/local/lib/python3.10/dist-packages

# Install system libraries required by PyTorch (Jetson only)
RUN if [ "$BUILD_TYPE" = "jetson-base" ]; then \
    apt-get update && apt-get install -y --no-install-recommends \
    libopenmpi3 libopenblas0 && \
    rm -rf /var/lib/apt/lists/*; \
    fi

# Create workspace
RUN mkdir -p /ros2_ws/src
WORKDIR /ros2_ws

# Copy package source
COPY . /ros2_ws/src/depth_anything_3_ros2

# Fix Windows line endings on all Python scripts and shell scripts
RUN find /ros2_ws/src/depth_anything_3_ros2 -type f \( -name "*.py" -o -name "*.sh" \) -exec sed -i 's/\r$//' {} \;

# Source ROS2 and build package
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && \
    colcon build --packages-select depth_anything_3_ros2 && \
    rm -rf build log"

# Setup entrypoint (fix Windows line endings if present)
COPY docker/ros_entrypoint.sh /ros_entrypoint.sh
RUN sed -i 's/\r$//' /ros_entrypoint.sh && chmod +x /ros_entrypoint.sh

# Environment setup
ENV ROS_DISTRO=humble
ENV AMENT_PREFIX_PATH=/ros2_ws/install/depth_anything_3_ros2
ENV PYTHONPATH=/ros2_ws/install/depth_anything_3_ros2/lib/python3.10/site-packages:${PYTHONPATH}

# Source ROS2 workspace in bashrc (both user and system-wide for docker exec)
# NOTE: dustynv Jetson containers use /opt/ros/humble/install/setup.bash
#       Standard OSRF containers use /opt/ros/humble/setup.bash
#       We add sourcing BEFORE the "[ -z "$PS1" ] && return" line in .bashrc
#       to ensure it runs for non-interactive shells (docker exec bash -c "...")
RUN if grep -q 'PS1.*return' ~/.bashrc; then \
        sed -i '/\[ -z "\$PS1" \] && return/i source /opt/ros/humble/install/setup.bash 2>/dev/null || source /opt/ros/humble/setup.bash\nsource /ros2_ws/install/setup.bash 2>/dev/null || true' ~/.bashrc; \
    else \
        echo "source /opt/ros/humble/install/setup.bash 2>/dev/null || source /opt/ros/humble/setup.bash" >> ~/.bashrc; \
        echo "source /ros2_ws/install/setup.bash 2>/dev/null || true" >> ~/.bashrc; \
    fi && \
    echo "source /opt/ros/humble/install/setup.bash 2>/dev/null || source /opt/ros/humble/setup.bash" >> /etc/bash.bashrc && \
    echo "source /ros2_ws/install/setup.bash 2>/dev/null || true" >> /etc/bash.bashrc && \
    echo "source /opt/ros/humble/install/setup.bash 2>/dev/null || source /opt/ros/humble/setup.bash" >> /etc/profile.d/ros2.sh && \
    echo "source /ros2_ws/install/setup.bash 2>/dev/null || true" >> /etc/profile.d/ros2.sh && \
    chmod +x /etc/profile.d/ros2.sh 2>/dev/null || true

# Install PyYAML for setup_models.py
RUN pip3 install --no-cache-dir pyyaml

# Copy setup script and model catalog
COPY scripts/setup_models.py /app/scripts/setup_models.py
COPY config/model_catalog.yaml /app/config/model_catalog.yaml
RUN chmod +x /app/scripts/setup_models.py

# Optionally download models at build time
ARG INSTALL_MODELS
ARG DOWNLOAD_MODELS_AT_BUILD
RUN if [ "$DOWNLOAD_MODELS_AT_BUILD" = "true" ] && [ -n "$INSTALL_MODELS" ]; then \
    echo "Downloading models: $INSTALL_MODELS"; \
    for model in $(echo $INSTALL_MODELS | tr ',' ' '); do \
    python3 /app/scripts/setup_models.py --model "$model" --no-config; \
    done; \
    fi

# Copy TensorRT build script (for Jetson)
COPY scripts/build_tensorrt_engine.py /app/scripts/build_tensorrt_engine.py
RUN chmod +x /app/scripts/build_tensorrt_engine.py

# Optionally build TensorRT engine at build time (Jetson only)
# Use BUILD_TENSORRT=true to enable, TENSORRT_RESOLUTION=0 for auto-detect
ARG BUILD_TENSORRT
ARG TENSORRT_MODEL
ARG TENSORRT_PRECISION
ARG TENSORRT_RESOLUTION
RUN if [ "$BUILD_TYPE" = "jetson-base" ] && [ "$BUILD_TENSORRT" = "true" ]; then \
    echo "Building TensorRT engine: $TENSORRT_MODEL ($TENSORRT_PRECISION)"; \
    mkdir -p /root/.cache/tensorrt /root/.cache/onnx; \
    if [ "$TENSORRT_RESOLUTION" = "0" ]; then \
    python3 /app/scripts/build_tensorrt_engine.py \
    --model "$TENSORRT_MODEL" \
    --precision "$TENSORRT_PRECISION" \
    --output-dir /root/.cache \
    --auto; \
    else \
    python3 /app/scripts/build_tensorrt_engine.py \
    --model "$TENSORRT_MODEL" \
    --precision "$TENSORRT_PRECISION" \
    --resolution "$TENSORRT_RESOLUTION" \
    --output-dir /root/.cache; \
    fi; \
    fi

# Environment variables for runtime configuration
ENV DA3_MODEL=""
ENV DA3_INFERENCE_HEIGHT=""
ENV DA3_INFERENCE_WIDTH=""
ENV DA3_VRAM_LIMIT_MB=""

# Non-root runtime user (match host UID/GID at build for X11 and bind mounts):
#   docker build --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) ...
# Compose passes DA3_UID/DA3_GID through these args (defaults 1000:1000).
ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=1000
ENV HOME=/home/ros
ENV HF_HOME=/home/ros/.cache/huggingface
ENV XDG_CACHE_HOME=/home/ros/.cache

RUN set -eux; \
    if ! getent group "${USER_GID}" >/dev/null; then \
        groupadd --gid "${USER_GID}" "${USERNAME}"; \
    fi; \
    if ! getent passwd "${USER_UID}" >/dev/null; then \
        useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash "${USERNAME}"; \
    fi; \
    RUNTIME_USER="$(getent passwd "${USER_UID}" | cut -d: -f1)"; \
    usermod -aG video,dialout "${RUNTIME_USER}" 2>/dev/null || true; \
    mkdir -p \
        /home/ros/.cache/huggingface \
        /home/ros/.cache/tensorrt \
        /home/ros/.cache/onnx \
        /app /tmp/da3_shared; \
    if [ -d /root/.cache ]; then \
        cp -a /root/.cache/. /home/ros/.cache/ 2>/dev/null || true; \
    fi; \
    echo "source /opt/ros/humble/install/setup.bash 2>/dev/null || source /opt/ros/humble/setup.bash" >> /home/ros/.bashrc; \
    echo "source /ros2_ws/install/setup.bash 2>/dev/null || true" >> /home/ros/.bashrc; \
    chown -R "${USER_UID}:${USER_GID}" /home/ros /ros2_ws /app /tmp/da3_shared

USER ${USER_UID}:${USER_GID}
WORKDIR /ros2_ws

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]

# Metadata
LABEL maintainer="your@email.com"
LABEL description="Depth Anything 3 ROS2 Wrapper with CUDA support"
LABEL version="1.0.0"
