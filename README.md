# Cloud LLM Inference Platform on Kubernetes

An end-to-end platform for serving large language models on AWS GPU instances: a **Streamlit** chat app, **vLLM** for GPU inference, **Docker** packaging, and an **RKE2** Kubernetes cluster managed with **Rancher**. A custom **InferenceService** operator (CRD, controller, RBAC, Helm chart) turns one YAML object into a running, scalable model server.

![End-to-end architecture](docs/figures/architecture.png)

**Stack:** AWS EC2 G4 (NVIDIA T4) · vLLM · Streamlit · Docker · Kubernetes · RKE2 · Rancher · Helm · CRDs · kopf operator · RBAC · Linux

## Contents

| Path | What it is |
| --- | --- |
| `app/` | Streamlit chat UI and a small, tested client for vLLM's OpenAI-compatible API (streaming over SSE) |
| `docker/` | Dockerfile for the UI and a Compose file that runs vLLM + UI on one GPU instance |
| `deploy/aws/` | Bootstrap for an EC2 G4 instance: NVIDIA driver, Docker, NVIDIA Container Toolkit |
| `deploy/rke2/` | RKE2 control-plane and agent configs, install scripts, NVIDIA GPU Operator values |
| `deploy/rancher/` | Rancher install (cert-manager + Helm) for cluster management and monitoring |
| `k8s/` | Plain manifests: CRD, vLLM Deployment/Service, chat UI with HPA and Ingress |
| `operator/` | `InferenceService` controller written with [kopf](https://kopf.readthedocs.io) |
| `charts/llm-platform/` | Helm chart: CRD, operator, ServiceAccount + ClusterRole + binding, chat UI, model servers |
| `scripts/` | Load test (`benchmark.py`) and the figure generator |
| `tests/` | Unit and contract tests (47) |

## 1. Single instance: Docker on EC2 G4

1. Launch a `g4dn.xlarge` (1× T4, 16 GB) with Ubuntu 22.04 and at least 100 GB of disk. Open port 8501 to your IP only; keep 8000 private.
2. Bootstrap the host, then reboot once so the driver loads:
   ```bash
   sudo bash deploy/aws/ec2-g4-bootstrap.sh && sudo reboot
   nvidia-smi
   ```
3. Start vLLM and the chat UI:
   ```bash
   cp docker/.env.example docker/.env       # choose the model
   docker compose -f docker/docker-compose.yml --env-file docker/.env up -d
   ```
4. Browse to `http://<instance-ip>:8501`.

The T4 has no bfloat16 support, so vLLM runs with `--dtype=half`. Models of 1.5B–3B parameters fit in fp16; a 7B model needs 4-bit weights (see `examples/inferenceservice-qwen7b-awq.yaml`).

## 2. Cluster: RKE2 + GPU Operator + Rancher

![RKE2 cluster topology](docs/figures/rke2-cluster.png)

```bash
# control-plane node (CPU instance)
sudo bash deploy/rke2/install-server.sh
# each GPU worker (g4dn), after ec2-g4-bootstrap.sh
sudo bash deploy/rke2/install-agent.sh

# NVIDIA GPU Operator, wired to RKE2's containerd
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia && helm repo update
helm install gpu-operator nvidia/gpu-operator -n gpu-operator --create-namespace \
  -f deploy/rke2/gpu-operator-values.yaml
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu

# Rancher for management and monitoring
RANCHER_HOSTNAME=rancher.example.com BOOTSTRAP_PASSWORD=... bash deploy/rancher/install-rancher.sh
```

RKE2 runs kube-apiserver, etcd, kube-scheduler and kube-controller-manager as static pods on the server node; `server-config.yaml` sets their flags, etcd snapshots every 6 hours, and a `CriticalAddonsOnly` taint that keeps workloads on the GPU agents.

## 3. The InferenceService operator

![Operator reconcile loop](docs/figures/operator-reconcile.png)

Install the CRD, operator, RBAC and chat UI with Helm:

```bash
helm install llm charts/llm-platform -n llm-platform --create-namespace
kubectl -n llm-platform get llmsvc -w
```

Then describe a model server in one object:

```yaml
apiVersion: inference.llmplatform.io/v1alpha1
kind: InferenceService
metadata:
  name: qwen7b
  namespace: llm-platform
spec:
  model: Qwen/Qwen2.5-7B-Instruct-AWQ
  quantization: awq
  dtype: half
  maxModelLen: 4096
  replicas: 1
  gpusPerReplica: 1        # also the tensor-parallel size
```

The controller validates the spec, creates `Deployment/vllm-<name>` and `Service/vllm-<name>` with owner references (deleting the resource cleans up both), and reports `Pending`, `Degraded`, `Ready`, `ScaledToZero` or `Invalid` in `status.phase`. The CRD has a scale subresource, so `kubectl scale llmsvc/qwen7b --replicas=2` works, and printer columns show the model, desired and ready replicas.

RBAC is least-privilege: the operator's ClusterRole covers its own resource and status, the Deployments and Services it owns, events, and the namespace and CRD discovery kopf needs.

## 4. Request path

![Request sequence](docs/figures/request-sequence.png)

The UI sends an OpenAI-style `POST /v1/chat/completions` with `stream=true`; vLLM schedules it into its running batch and returns tokens as server-sent events, which the UI renders as they arrive. It also shows time to first token and total time per answer.

## Design choices

- **`Recreate` rollout for model servers:** each pod holds a whole GPU, so a rolling update would need a spare GPU to start the new pod.
- **Long startup probe:** the first start downloads the weights; `/health` gets up to 15 minutes before liveness checks begin.
- **Shared memory volume:** `/dev/shm` is a memory-backed `emptyDir`, which vLLM's workers need for tensor parallelism.
- **Sticky sessions for the UI:** Streamlit keeps session state per pod, so the Service uses `ClientIP` affinity and the Ingress uses cookie affinity.
- **Control plane kept clean:** GPU pods select `node-role.llm-platform/gpu=true` and request `nvidia.com/gpu`, so the scheduler only places them on GPU agents.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q                      # 47 tests
```

The tests cover the streaming client (against a mocked HTTP server), the operator's manifest builders and validation, the handlers with a faked Kubernetes API, the contract between the CRD schema and the operator's defaults, and static checks on the manifests, RKE2 and Compose files. CI also lints the Helm chart, renders it and validates the output and the plain manifests against Kubernetes 1.30 schemas with kubeconform, lints the shell scripts, and builds both images.

To measure serving performance on your own instance:

```bash
python scripts/benchmark.py --base-url http://<host>:8000/v1 --model chat-model --concurrency 1 4 8
```

It reports time to first token, latency percentiles and streamed chunks per second at each concurrency level. Results depend on the model, context length and instance, so none are bundled here.

## Next steps

- Autoscale model servers on queue depth (vLLM's `/metrics`, `vllm:num_requests_waiting`) with KEDA or the custom-metrics API.
- Leader election so the operator can run more than one replica.
- Persistent model cache (EBS or EFS) instead of `emptyDir`, to skip the download on restarts.

## License

MIT
