#!/usr/bin/env bash
# Bootstrap an EC2 G4 instance (g4dn.*, NVIDIA T4) on Ubuntu 22.04 for GPU containers.
# Use as EC2 user-data, or run once by hand:  sudo bash ec2-g4-bootstrap.sh
# Installs: NVIDIA driver, Docker Engine, NVIDIA Container Toolkit.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ca-certificates curl gnupg git ubuntu-drivers-common

# 1. NVIDIA driver (the server branch recommended for the T4)
if ! command -v nvidia-smi >/dev/null 2>&1; then
  ubuntu-drivers install --gpgpu
fi

# 2. Docker Engine
if ! command -v docker >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  # shellcheck disable=SC1091
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
  usermod -aG docker ubuntu || true
fi

# 3. NVIDIA Container Toolkit, so containers can request the GPU
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -y
  apt-get install -y nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

echo "Bootstrap finished. Reboot once so the NVIDIA driver loads, then check:"
echo "  nvidia-smi"
echo "  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi"
