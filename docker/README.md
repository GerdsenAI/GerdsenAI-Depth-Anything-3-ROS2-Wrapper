# Docker Deployment Guide

This guide explains how to build and run the Depth Anything 3 ROS2 wrapper using Docker.

## Prerequisites

- Docker Engine 20.10+
- Docker Compose 2.0+
- For GPU support: NVIDIA Docker runtime (`nvidia-docker2`)

### Adding User to Docker Group

To run Docker commands without `sudo`, add your user to the docker group:

```bash
sudo usermod -aG docker $USER
```

**Important**: Log out and back in for group changes to take effect, or run:
```bash
newgrp docker
```

Verify with: `docker run hello-world`

### Installing NVIDIA Docker Runtime

```bash
# Add NVIDIA Docker repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list

# Install nvidia-docker2
sudo apt-get update
sudo apt-get install -y nvidia-docker2

# Restart Docker
sudo systemctl restart docker

# Test GPU access
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

## Quick Start

> **Important**: No pre-built Docker images are published to Docker Hub or any container registry. You must build the images locally using the commands below. Running `docker-compose pull` will fail.
>
> Images run as a non-root user. Compose does **not** use `privileged: true`.
> GPU access is `runtime: nvidia`. USB cameras use `--device` plus the `video`
> group. Host networking is the ROS 2 DDS default; set `DA3_NETWORK_MODE=bridge`
> to isolate the container network.

### Complete Docker Installation (3 Steps)

```bash
# Step 1: Clone the repository
git clone https://github.com/GerdsenAI/GerdsenAI-Depth-Anything-3-ROS2-Wrapper.git
cd GerdsenAI-Depth-Anything-3-ROS2-Wrapper

# Step 2: Build and run (choose GPU or CPU)
docker-compose up -d depth-anything-3-gpu    # For GPU (requires nvidia-docker)
# OR
docker-compose up -d depth-anything-3-cpu    # For CPU-only

# Step 3: Enter container and run the node
docker exec -it da3_ros2_gpu bash            # For GPU container
# OR
docker exec -it da3_ros2_cpu bash            # For CPU container

# Inside the container:
ros2 run depth_anything_3_ros2 depth_anything_3_node --ros-args -p device:=cuda
```

### Option 1: Docker Compose (Recommended)

#### CPU-Only Mode
```bash
# Build and run
docker-compose up -d depth-anything-3-cpu

# Attach to container
docker exec -it da3_ros2_cpu bash

# Inside container, test the node
ros2 run depth_anything_3_ros2 depth_anything_3_node --ros-args -p device:=cpu
```

#### GPU Mode
```bash
# Build and run
docker-compose up -d depth-anything-3-gpu

# Attach to container
docker exec -it da3_ros2_gpu bash

# Inside container, test the node
ros2 run depth_anything_3_ros2 depth_anything_3_node --ros-args -p device:=cuda
```

#### Development Mode (Source Mounted)
```bash
# Start development container
docker-compose up -d depth-anything-3-dev

# Attach and rebuild after code changes
docker exec -it da3_ros2_dev bash
cd /ros2_ws
colcon build --packages-select depth_anything_3_ros2
source install/setup.bash
```

#### USB Camera Example (Standalone)
```bash
# Run with USB camera connected at /dev/video0 (override with DA3_CAMERA_DEVICE)
docker-compose up depth-anything-3-usb-camera
```

Containers run as a non-root `ros` user (UID/GID 1000 by default). Compose maps
`DA3_UID`/`DA3_GID` to Dockerfile `USER_UID`/`USER_GID`. Host `./models` keeps
host ownership (a previous root container can leave it unwritable):

```bash
export DA3_UID="$(id -u)"
export DA3_GID="$(id -g)"
mkdir -p models
bash scripts/prepare_host_cache.sh
docker compose build depth-anything-3-cpu
```

### Option 2: Manual Docker Build

#### Build CPU Image
```bash
docker build -t depth_anything_3_ros2:cpu \
    --build-arg BUILD_TYPE=base \
    --build-arg USER_UID=$(id -u) \
    --build-arg USER_GID=$(id -g) \
    .
```

#### Build GPU Image
```bash
docker build -t depth_anything_3_ros2:gpu \
    --build-arg BUILD_TYPE=cuda-base \
    --build-arg CUDA_VERSION=12.2.0 \
    --build-arg USER_UID=$(id -u) \
    --build-arg USER_GID=$(id -g) \
    .
```

#### Run Container
```bash
# CPU mode
docker run -it --rm \
    --network host \
    -e DISPLAY=$DISPLAY \
    -e HF_HOME=/home/ros/.cache/huggingface \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v $(pwd)/models:/home/ros/.cache/huggingface:rw \
    depth_anything_3_ros2:cpu

# GPU mode (NVIDIA runtime; no privileged flag). Camera is optional.
docker run -it --rm \
    --runtime=nvidia \
    --gpus all \
    --network host \
    --group-add video \
    --device-cgroup-rule 'c 81:* rmw' \
    --device-cgroup-rule 'c 189:* rmw' \
    -e DISPLAY=$DISPLAY \
    -e HF_HOME=/home/ros/.cache/huggingface \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v $(pwd)/models:/home/ros/.cache/huggingface:rw \
    depth_anything_3_ros2:gpu

# Optional: map a USB camera (or use the usb-camera Compose service)
#   --device /dev/video0:/dev/video0 \
```

`--network host` is the ROS 2 default so DDS multicast discovery works on the
host/LAN. The container then shares the host network namespace (no published-port
isolation). To use bridge networking instead:

```bash
DA3_NETWORK_MODE=bridge docker compose up -d depth-anything-3-cpu
# Then set ROS_STATIC_PEERS, Fast-DDS initial peers, or CYCLONEDDS_URI.
```

## Using the Container

### Basic Commands

Once inside the container:

```bash
# Source workspace (if not automatic)
source /ros2_ws/install/setup.bash

# Run the node
ros2 run depth_anything_3_ros2 depth_anything_3_node

# Launch with parameters
ros2 launch depth_anything_3_ros2 depth_anything_3.launch.py \
    image_topic:=/camera/image_raw \
    model_name:=depth-anything/DA3-BASE \
    device:=cuda

# List available topics
ros2 topic list

# Monitor depth output
ros2 topic hz /depth_anything_3/depth
```

### With USB Camera

```bash
# Terminal 1: Start camera
ros2 run v4l2_camera v4l2_camera_node --ros-args \
    -p image_size:="[640,480]" \
    -r __ns:=/camera

# Terminal 2: Start depth estimation
ros2 launch depth_anything_3_ros2 depth_anything_3.launch.py \
    image_topic:=/camera/image_raw
```

### Visualization with RViz2

```bash
# Allow X11 forwarding (run on host)
xhost +local:docker

# Inside container
rviz2 -d /ros2_ws/install/depth_anything_3_ros2/share/depth_anything_3_ros2/rviz/depth_view.rviz
```

## Volume Mounts Explained

| Host Path | Container Path | Purpose |
|-----------|---------------|---------|
| `./models` | `/home/ros/.cache/huggingface` | Model cache (avoid re-downloading) |
| `./examples` | `/examples` | Test images and scripts |
| `/tmp/.X11-unix` | `/tmp/.X11-unix` | X11 display for RViz2 |
| `${DA3_CAMERA_DEVICE:-/dev/video0}` | `/dev/video0` | USB camera (usb-camera service only) |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ROS_DOMAIN_ID` | `0` | ROS2 domain ID for network isolation |
| `DISPLAY` | Host `$DISPLAY` | X11 display for GUI applications |
| `NVIDIA_VISIBLE_DEVICES` | `all` | GPU devices accessible to container |
| `NVIDIA_DRIVER_CAPABILITIES` | `all` | NVIDIA runtime capabilities (override to `compute,utility` to tighten) |
| `DA3_NETWORK_MODE` | `host` | Compose `network_mode`. Use `bridge` plus DDS peer config to isolate |
| `DA3_UID` / `DA3_GID` | `1000` | Build-time container user UID/GID |
| `DA3_CAMERA_DEVICE` | `/dev/video0` | USB camera node for the usb-camera service |
| `HF_HOME` | `/home/ros/.cache/huggingface` | Hugging Face model cache |

## Multi-Container Setup

Run multiple instances for different cameras:

```bash
# Create custom docker-compose override
cat > docker-compose.override.yml <<EOF
version: '3.8'
services:
  camera1:
    extends: depth-anything-3-gpu
    container_name: da3_cam1
    environment:
      - ROS_NAMESPACE=/cam1
    command: >
      bash -c "
      source /ros2_ws/install/setup.bash &&
      ros2 launch depth_anything_3_ros2 depth_anything_3.launch.py
      namespace:=/cam1 image_topic:=/cam1/image_raw
      "

  camera2:
    extends: depth-anything-3-gpu
    container_name: da3_cam2
    environment:
      - ROS_NAMESPACE=/cam2
    command: >
      bash -c "
      source /ros2_ws/install/setup.bash &&
      ros2 launch depth_anything_3_ros2 depth_anything_3.launch.py
      namespace:=/cam2 image_topic:=/cam2/image_raw
      "
EOF

docker-compose up -d camera1 camera2
```

## Troubleshooting

### GPU Not Detected
```bash
# Inside container, check CUDA
python3 -c "import torch; print(torch.cuda.is_available())"
nvidia-smi

# If false, ensure nvidia-docker2 is installed and container uses --gpus flag
```

### X11 Display Issues
```bash
# On host
xhost +local:docker

# Check DISPLAY variable inside container
echo $DISPLAY
```

### Permission Denied for Docker Socket
```bash
# Error: permission denied while trying to connect to the Docker daemon socket
# Add user to docker group:
sudo usermod -aG docker $USER
# Log out and back in, or run: newgrp docker
```

### Permission Denied for Camera
```bash
# Default compose/run.sh map the camera device and add the video group.
# On the host:
sudo usermod -aG video $USER

# Pass a non-default node:
DA3_CAMERA_DEVICE=/dev/video1 docker compose up depth-anything-3-usb-camera

# Jetson CSI/Argus only, if V4L device mapping is not enough:
docker compose -f docker-compose.yml -f docker-compose.privileged.yml \
  up depth-anything-3-jetson
```

### Model Download Issues
```bash
# Pre-download models on host
python3 -c "from huggingface_hub import snapshot_download; \
    snapshot_download('depth-anything/DA3-BASE', cache_dir='./models')"

# Then models will be available in container via volume mount
```

## Performance Optimization

### Reduce Build Time
```bash
# Use Docker BuildKit
export DOCKER_BUILDKIT=1
docker build --build-arg BUILD_TYPE=cuda-base -t depth_anything_3_ros2:gpu .
```

### Reduce Image Size
```bash
# Multi-stage build already optimized
# Check image size
docker images | grep depth_anything_3_ros2

# Clean up intermediate images
docker image prune -f
```

### Network Performance
```bash
# Use host network mode for best ROS2 performance
docker run --network host ...
```

## Jetson Deployment

For NVIDIA Jetson devices (Orin AGX, Orin NX, Orin Nano):

### Prerequisites

- JetPack 6.2+ (L4T r36.4.x) with TensorRT 10.3 for optimal performance
- Docker with NVIDIA container runtime
- ~15GB disk space for the built image

### Quick Start (Jetson) - Host-Container Split Mode (Recommended)

The recommended deployment uses a host-container split architecture:
- **Host**: Runs TensorRT 10.3 inference service (35 FPS)
- **Container**: Runs ROS2 node with PyTorch fallback

This approach achieves 6.8x speedup over container-only PyTorch inference.

```bash
# Clone and enter repository (on Jetson)
git clone https://github.com/GerdsenAI/GerdsenAI-Depth-Anything-3-ROS2-Wrapper.git
cd GerdsenAI-Depth-Anything-3-ROS2-Wrapper

# Deploy with host-container split (builds engine + starts TRT service)
bash scripts/deploy_jetson.sh --host-trt

# The script will:
# 1. Check TensorRT 10.3 on host
# 2. Download ONNX model from HuggingFace
# 3. Build TensorRT FP16 engine (~2 min)
# 4. Start host TRT inference service
# 5. Launch Docker container

# Inside container (ROS2 is auto-sourced):
ros2 launch depth_anything_3_ros2 depth_anything_3.launch.py \
  image_topic:=/camera/image_raw
```

### Architecture (Host-Container Split with Shared Memory IPC)

```
[Container: ROS2 Node] <-- /dev/shm/da3 --> [Host: TRT Service]
      |                                              |
      v                                              v
/image_raw (sub)                           TRT 10.3 engine
/depth (pub)                               ~15ms inference + ~8ms IPC
```

The container uses `SharedMemoryInferenceFast` to communicate with the host `trt_inference_service_shm.py` via RAM-backed shared memory (`/dev/shm/da3`). This achieves **23+ FPS real-world** (43+ FPS processing capacity) vs ~11 FPS with the old file-based IPC.

### Container-Only Mode (Fallback)

If TensorRT is not needed or unavailable, use PyTorch inference:

```bash
# Build the Jetson image (~45 minutes)
docker compose build depth-anything-3-jetson

# Run the container
docker compose up -d depth-anything-3-jetson

# Enter the container (ROS2 is auto-sourced)
docker exec -it da3_ros2_jetson bash

# Inside container: test inference (~5 FPS with PyTorch)
ros2 launch depth_anything_3_ros2 depth_anything_3.launch.py \
  image_topic:=/camera/image_raw \
  model_name:=depth-anything/DA3-SMALL \
  log_inference_time:=true
```

### Windows to Jetson Workflow

If cloning on Windows and transferring to Jetson:

```bash
# On Windows: Fix line endings before transfer
# The Dockerfile handles this automatically with:
# RUN sed -i 's/\r$//' /ros_entrypoint.sh

# Transfer to Jetson (from Windows)
scp -r . user@jetson-ip:~/depth_anything_3_ros2/
```

### Known Jetson Build Requirements

| Component | Requirement | Notes |
|-----------|-------------|-------|
| **Base Image** | `dustynv/ros:humble-desktop-l4t-r36.4.0` | No NGC auth required |
| **torchvision** | Build from source | NVIDIA wheel ABI mismatch |
| **cv_bridge** | Build from source | OpenCV version conflict |
| **pycolmap/evo** | Runtime patched | No ARM64 wheels |
| **Final Image Size** | ~14.9GB | Includes PyTorch, ROS2, models |
| **Host TensorRT** | 10.3+ (JetPack 6.2+) | For host-container split mode |

### Validated Performance

Measured on Jetson Orin NX 16GB (2026-02-05):

| Backend | Model | Resolution | FPS | Latency | Notes |
|---------|-------|------------|-----|---------|-------|
| PyTorch FP32 | DA3-SMALL | 518x518 | ~5 | ~193ms | Baseline (not for production) |
| TensorRT FP16 + SHM IPC | DA3-SMALL | 518x518 | **23+ / 43+** | ~23ms | Real-world / capacity |

**TensorRT with Shared Memory IPC Details:**
- Platform: Jetson Orin NX 16GB (JetPack 6.2, L4T r36.4.0)
- TensorRT: 10.3 (host), `trt_inference_service_shm.py`
- IPC: `/dev/shm/da3` (RAM-backed, ~8ms overhead)
- Total latency: ~15ms inference + ~8ms IPC = ~23ms
- Real-world FPS limited by USB camera (~24 FPS input)

### Deploy Script Options

```bash
# Full deployment (build engine + start container)
bash scripts/deploy_jetson.sh --host-trt

# Build TensorRT engine only (no container)
bash scripts/deploy_jetson.sh --build-only

# Start container only (skip engine build)
bash scripts/deploy_jetson.sh --run-only --host-trt

# Show help
bash scripts/deploy_jetson.sh --help
```

### Manual Build (Alternative)

```bash
# Build Jetson image directly
docker build -t depth_anything_3_ros2:jetson \
    --build-arg BUILD_TYPE=jetson-base \
    --build-arg L4T_VERSION=r36.2.0 \
    --build-arg USER_UID=$(id -u) \
    --build-arg USER_GID=$(id -g) \
    .

# Run with GPU access (NVIDIA runtime; map a camera only when needed)
docker run -it --rm \
    --runtime=nvidia \
    --gpus all \
    --network host \
    --group-add video \
    --device-cgroup-rule 'c 81:* rmw' \
    depth_anything_3_ros2:jetson

# Optional USB camera:
#   --device /dev/video0:/dev/video0
```

## Cleanup

```bash
# Stop all containers
docker-compose down

# Remove images
docker rmi depth_anything_3_ros2:cpu depth_anything_3_ros2:gpu

# Clean up models cache (optional)
rm -rf models/*
```

## Advanced Usage

### Custom Model Path
```bash
docker run -it --rm \
    -v /path/to/custom/models:/models:ro \
    depth_anything_3_ros2:gpu \
    bash -c "ros2 run depth_anything_3_ros2 depth_anything_3_node \
        --ros-args -p model_name:=/models/my_custom_model"
```

### Resource Limits
```bash
# Limit GPU memory
docker run --gpus '"device=0,memory=4096"' ...

# Limit CPU and RAM
docker run --cpus=4 --memory=8g ...
```

## Support

For Docker-related issues:
- Check Docker logs: `docker logs <container_name>`
- Inspect container: `docker inspect <container_name>`
- Check resource usage: `docker stats`

For package issues, refer to the main README.md
