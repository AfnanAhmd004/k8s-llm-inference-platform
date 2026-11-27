#!/usr/bin/env bash
# Install the RKE2 control plane. Run as root on the control-plane node.
set -euo pipefail

mkdir -p /etc/rancher/rke2
cp "$(dirname "$0")/server-config.yaml" /etc/rancher/rke2/config.yaml
echo "Edit /etc/rancher/rke2/config.yaml (token, tls-san) before continuing." >&2

curl -sfL https://get.rke2.io | INSTALL_RKE2_TYPE=server sh -
systemctl enable --now rke2-server.service

# kubectl, crictl and the kubeconfig that RKE2 ships
export PATH=$PATH:/var/lib/rancher/rke2/bin
export KUBECONFIG=/etc/rancher/rke2/rke2.yaml
kubectl get nodes -o wide
kubectl -n kube-system get pods   # apiserver, etcd, scheduler, controller-manager, canal, coredns
