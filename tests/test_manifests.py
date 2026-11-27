"""Static checks on the plain manifests and the RKE2 / compose configs."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def docs(path):
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


def test_all_yaml_parses():
    files = [p for p in ROOT.rglob("*.yaml") if "templates" not in p.parts]
    assert files
    for p in files:
        docs(p)


def test_vllm_pods_request_a_gpu_and_land_on_gpu_nodes():
    dep = [d for d in docs(ROOT / "k8s/10-vllm.yaml") if d["kind"] == "Deployment"][0]
    spec = dep["spec"]["template"]["spec"]
    assert spec["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == 1
    agent = yaml.safe_load((ROOT / "deploy/rke2/agent-config.yaml").read_text())
    gpu_label = {l.split("=")[0]: l.split("=")[1] for l in agent["node-label"]}
    for k, v in spec["nodeSelector"].items():
        assert gpu_label[k] == v


def test_chat_service_points_at_vllm_service():
    chat = [d for d in docs(ROOT / "k8s/20-chat.yaml") if d["kind"] == "Deployment"][0]
    env = {e["name"]: e["value"] for e in chat["spec"]["template"]["spec"]["containers"][0]["env"]}
    vllm_svc = [d for d in docs(ROOT / "k8s/10-vllm.yaml") if d["kind"] == "Service"][0]
    assert f"http://{vllm_svc['metadata']['name']}:8000/v1" == env["VLLM_BASE_URL"]


def test_control_plane_is_tainted_and_etcd_snapshots_on():
    server = yaml.safe_load((ROOT / "deploy/rke2/server-config.yaml").read_text())
    assert any("NoExecute" in t for t in server["node-taint"])
    assert server["etcd-snapshot-retention"] >= 1


def test_compose_reserves_gpu_and_uses_half_precision():
    compose = yaml.safe_load((ROOT / "docker/docker-compose.yml").read_text())
    vllm = compose["services"]["vllm"]
    assert vllm["deploy"]["resources"]["reservations"]["devices"][0]["capabilities"] == ["gpu"]
    assert "--dtype=half" in vllm["command"]
    assert compose["services"]["chat"]["depends_on"]["vllm"]["condition"] == "service_healthy"
