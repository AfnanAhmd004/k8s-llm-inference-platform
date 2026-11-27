#!/usr/bin/env bash
# Join a GPU worker to the RKE2 cluster. Run as root on each agent node.
# Run deploy/aws/ec2-g4-bootstrap.sh first so the NVIDIA driver is present.
set -euo pipefail

mkdir -p /etc/rancher/rke2
cp "$(dirname "$0")/agent-config.yaml" /etc/rancher/rke2/config.yaml
echo "Edit /etc/rancher/rke2/config.yaml (server, token) before continuing." >&2

curl -sfL https://get.rke2.io | INSTALL_RKE2_TYPE=agent sh -
systemctl enable --now rke2-agent.service
journalctl -u rke2-agent --no-pager -n 20
