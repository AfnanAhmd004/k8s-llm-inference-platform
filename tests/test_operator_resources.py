import pytest

from llm_operator import resources as r

BASE = {"model": "Qwen/Qwen2.5-1.5B-Instruct"}


def container(dep):
    return dep["spec"]["template"]["spec"]["containers"][0]


def test_defaults_target_one_t4():
    dep = r.build_deployment("chat-model", "llm-platform", BASE)
    c = container(dep)
    assert dep["metadata"]["name"] == "vllm-chat-model"
    assert dep["spec"]["replicas"] == 1
    assert dep["spec"]["strategy"]["type"] == "Recreate"
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert "--dtype=half" in c["args"]            # T4 has no bfloat16
    assert "--tensor-parallel-size=1" in c["args"]
    assert "--served-model-name=chat-model" in c["args"]
    assert dep["spec"]["template"]["spec"]["runtimeClassName"] == "nvidia"


def test_selector_matches_pod_and_service_labels():
    dep = r.build_deployment("m", "ns", BASE)
    svc = r.build_service("m", "ns")
    pod_labels = dep["spec"]["template"]["metadata"]["labels"]
    for k, v in dep["spec"]["selector"]["matchLabels"].items():
        assert pod_labels[k] == v
    for k, v in svc["spec"]["selector"].items():
        assert pod_labels[k] == v
    assert svc["spec"]["ports"][0]["port"] == r.VLLM_PORT


def test_tensor_parallel_and_quantization_args():
    spec = {**BASE, "gpusPerReplica": 4, "quantization": "awq", "maxModelLen": 8192,
            "extraArgs": ["--enable-prefix-caching"]}
    c = container(r.build_deployment("big", "ns", spec))
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 4
    assert {"--tensor-parallel-size=4", "--quantization=awq", "--max-model-len=8192",
            "--enable-prefix-caching"} <= set(c["args"])


def test_hf_token_secret_becomes_env():
    c = container(r.build_deployment("m", "ns", {**BASE, "hfTokenSecret": "hf"}))
    assert c["env"][0]["valueFrom"]["secretKeyRef"] == {"name": "hf", "key": "token"}


def test_probes_and_shared_memory():
    dep = r.build_deployment("m", "ns", BASE)
    c = container(dep)
    assert c["startupProbe"]["httpGet"]["path"] == "/health"
    assert c["startupProbe"]["failureThreshold"] * c["startupProbe"]["periodSeconds"] >= 600
    shm = [v for v in dep["spec"]["template"]["spec"]["volumes"] if v["name"] == "shm"][0]
    assert shm["emptyDir"]["medium"] == "Memory"


@pytest.mark.parametrize("name,spec", [
    ("Bad_Name", BASE),
    ("ok", {}),
    ("ok", {**BASE, "replicas": -1}),
    ("ok", {**BASE, "gpusPerReplica": 3}),
    ("ok", {**BASE, "dtype": "int3"}),
    ("ok", {**BASE, "gpuMemoryUtilization": 0.99}),
    ("ok", {**BASE, "maxModelLen": 10}),
    ("ok", {**BASE, "quantization": "magic"}),
    ("ok", {**BASE, "extraArgs": "--flag"}),
])
def test_invalid_specs_are_rejected(name, spec):
    with pytest.raises(r.SpecError):
        r.build_deployment(name, "ns", spec)


@pytest.mark.parametrize("desired,ready,phase", [
    (0, 0, "ScaledToZero"), (2, None, "Pending"), (2, 1, "Degraded"), (2, 2, "Ready"),
])
def test_compute_status(desired, ready, phase):
    st = r.compute_status("m", "ns", desired, ready)
    assert st["phase"] == phase
    assert st["endpoint"] == "http://vllm-m.ns.svc.cluster.local:8000/v1"
