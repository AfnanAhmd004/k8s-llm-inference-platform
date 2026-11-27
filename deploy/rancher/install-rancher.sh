#!/usr/bin/env bash
# Install Rancher on the RKE2 cluster for central management and monitoring.
# Needs helm and a DNS name that resolves to the cluster ingress.
set -euo pipefail
RANCHER_HOSTNAME=${RANCHER_HOSTNAME:?set RANCHER_HOSTNAME, e.g. rancher.example.com}
BOOTSTRAP_PASSWORD=${BOOTSTRAP_PASSWORD:?set BOOTSTRAP_PASSWORD}

helm repo add jetstack https://charts.jetstack.io
helm repo add rancher-stable https://releases.rancher.com/server-charts/stable
helm repo update

# cert-manager issues Rancher's TLS certificate
helm upgrade --install cert-manager jetstack/cert-manager \
  --namespace cert-manager --create-namespace --set crds.enabled=true

helm upgrade --install rancher rancher-stable/rancher \
  --namespace cattle-system --create-namespace \
  --set hostname="$RANCHER_HOSTNAME" \
  --set bootstrapPassword="$BOOTSTRAP_PASSWORD" \
  --set replicas=1

kubectl -n cattle-system rollout status deploy/rancher
echo "Rancher UI: https://$RANCHER_HOSTNAME  (enable Monitoring from Cluster Tools for GPU and pod metrics)"
