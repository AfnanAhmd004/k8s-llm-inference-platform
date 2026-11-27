"""Pure functions that turn an InferenceService spec into Kubernetes objects.

No API calls happen here, so everything the operator creates can be unit-tested.
"""
from __future__ import annotations

import re
from typing import Any

GROUP = "inference.llmplatform.io"
VERSION = "v1alpha1"
PLURAL = "inferenceservices"
KIND = "InferenceService"

DEFAULT_IMAGE = "vllm/vllm-openai:latest"
VLLM_PORT = 8000
DTYPES = {"auto", "half", "float16", "bfloat16", "float32"}
QUANTIZATIONS = {"awq", "gptq", "fp8", "bitsandbytes"}
_DNS1123 = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")

DEFAULTS: dict[str, Any] = {
    "replicas": 1,
    "gpusPerReplica": 1,
    "dtype": "half",
    "gpuMemoryUtilization": 0.9,
    "image": DEFAULT_IMAGE,
    "nodeSelector": {"node-role.llm-platform/gpu": "true"},
    "runtimeClassName": "nvidia",
    "shmSize": "2Gi",
    "extraArgs": [],
}


class SpecError(ValueError):
    """Raised for an InferenceService spec the operator refuses to apply."""


def with_defaults(spec: dict) -> dict:
    merged = {**DEFAULTS, **{k: v for k, v in (spec or {}).items() if v is not None}}
    merged.setdefault("servedModelName", None)
    return merged


def validate(name: str, spec: dict) -> dict:
    """Return the spec with defaults applied, or raise SpecError."""
    if not _DNS1123.match(name or ""):
        raise SpecError(f"name {name!r} is not a valid DNS-1123 label")
    s = with_defaults(spec)
    if not isinstance(s.get("model"), str) or not s["model"].strip():
        raise SpecError("spec.model is required")
    if not isinstance(s["replicas"], int) or not 0 <= s["replicas"] <= 16:
        raise SpecError("spec.replicas must be an integer in [0, 16]")
    if not isinstance(s["gpusPerReplica"], int) or s["gpusPerReplica"] not in (1, 2, 4, 8):
        raise SpecError("spec.gpusPerReplica must be 1, 2, 4 or 8 (tensor-parallel size)")
    if s["dtype"] not in DTYPES:
        raise SpecError(f"spec.dtype must be one of {sorted(DTYPES)}")
    util = s["gpuMemoryUtilization"]
    if not isinstance(util, (int, float)) or not 0.1 <= util <= 0.95:
        raise SpecError("spec.gpuMemoryUtilization must be in [0.1, 0.95]")
    if "maxModelLen" in s and (not isinstance(s["maxModelLen"], int) or s["maxModelLen"] < 256):
        raise SpecError("spec.maxModelLen must be an integer >= 256")
    if s.get("quantization") and s["quantization"] not in QUANTIZATIONS:
        raise SpecError(f"spec.quantization must be one of {sorted(QUANTIZATIONS)}")
    if not isinstance(s["extraArgs"], list) or not all(isinstance(a, str) for a in s["extraArgs"]):
        raise SpecError("spec.extraArgs must be a list of strings")
    return s


def served_name(name: str, spec: dict) -> str:
    return spec.get("servedModelName") or name


def labels(name: str) -> dict[str, str]:
    return {
        "app.kubernetes.io/name": "vllm",
        "app.kubernetes.io/instance": name,
        "app.kubernetes.io/managed-by": "llm-operator",
    }


def vllm_args(name: str, spec: dict) -> list[str]:
    args = [
        f"--model={spec['model']}",
        f"--served-model-name={served_name(name, spec)}",
        f"--dtype={spec['dtype']}",
        f"--gpu-memory-utilization={spec['gpuMemoryUtilization']}",
        f"--tensor-parallel-size={spec['gpusPerReplica']}",
        f"--port={VLLM_PORT}",
    ]
    if spec.get("maxModelLen"):
        args.append(f"--max-model-len={spec['maxModelLen']}")
    if spec.get("quantization"):
        args.append(f"--quantization={spec['quantization']}")
    return args + list(spec.get("extraArgs", []))


def build_deployment(name: str, namespace: str, spec: dict) -> dict:
    s = validate(name, spec)
    lbl = labels(name)
    env = []
    if s.get("hfTokenSecret"):
        env.append({
            "name": "HUGGING_FACE_HUB_TOKEN",
            "valueFrom": {"secretKeyRef": {"name": s["hfTokenSecret"], "key": "token"}},
        })
    probe = {"httpGet": {"path": "/health", "port": "http"}}
    pod_spec: dict[str, Any] = {
        "nodeSelector": s["nodeSelector"],
        "containers": [{
            "name": "vllm",
            "image": s["image"],
            "args": vllm_args(name, s),
            "env": env,
            "ports": [{"name": "http", "containerPort": VLLM_PORT}],
            "resources": {
                "requests": {"cpu": "2", "memory": "8Gi"},
                "limits": {"nvidia.com/gpu": s["gpusPerReplica"]},
            },
            "startupProbe": {**probe, "periodSeconds": 10, "failureThreshold": 90},
            "readinessProbe": {**probe, "periodSeconds": 10},
            "livenessProbe": {**probe, "periodSeconds": 30},
            "volumeMounts": [
                {"name": "hf-cache", "mountPath": "/root/.cache/huggingface"},
                {"name": "shm", "mountPath": "/dev/shm"},
            ],
        }],
        "volumes": [
            {"name": "hf-cache", "emptyDir": {}},
            {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": s["shmSize"]}},
        ],
    }
    if s.get("runtimeClassName"):
        pod_spec["runtimeClassName"] = s["runtimeClassName"]
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": f"vllm-{name}", "namespace": namespace, "labels": lbl},
        "spec": {
            "replicas": s["replicas"],
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": {k: lbl[k] for k in ("app.kubernetes.io/name", "app.kubernetes.io/instance")}},
            "template": {"metadata": {"labels": lbl}, "spec": pod_spec},
        },
    }


def build_service(name: str, namespace: str) -> dict:
    lbl = labels(name)
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": f"vllm-{name}", "namespace": namespace, "labels": lbl},
        "spec": {
            "selector": {k: lbl[k] for k in ("app.kubernetes.io/name", "app.kubernetes.io/instance")},
            "ports": [{"name": "http", "port": VLLM_PORT, "targetPort": "http"}],
        },
    }


def endpoint(name: str, namespace: str) -> str:
    return f"http://vllm-{name}.{namespace}.svc.cluster.local:{VLLM_PORT}/v1"


def compute_status(name: str, namespace: str, desired: int, ready: int | None) -> dict:
    ready = ready or 0
    if desired == 0:
        phase = "ScaledToZero"
    elif ready >= desired:
        phase = "Ready"
    elif ready > 0:
        phase = "Degraded"
    else:
        phase = "Pending"
    return {
        "phase": phase,
        "readyReplicas": ready,
        "desiredReplicas": desired,
        "endpoint": endpoint(name, namespace),
    }
