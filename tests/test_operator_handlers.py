"""Handler behaviour with the Kubernetes API replaced by fakes."""
import logging
from types import SimpleNamespace

import kopf
import pytest

from llm_operator import handlers


class Patch:
    def __init__(self):
        self.status = {}


BODY = {"apiVersion": "inference.llmplatform.io/v1alpha1", "kind": "InferenceService",
        "metadata": {"name": "chat-model", "namespace": "llm-platform", "uid": "1234"}}


def test_reconcile_applies_deployment_then_service(monkeypatch):
    applied = []
    monkeypatch.setattr(handlers, "_apply", lambda obj, owner: applied.append(obj["kind"]))
    patch = Patch()
    handlers.reconcile(name="chat-model", namespace="llm-platform",
                       spec={"model": "Qwen/Qwen2.5-1.5B-Instruct"}, body=BODY, patch=patch,
                       logger=logging.getLogger("test"))
    assert applied == ["Deployment", "Service"]
    assert patch.status["phase"] == "Pending"
    assert patch.status["endpoint"].endswith(":8000/v1")


def test_reconcile_marks_invalid_spec_and_stops_retrying(monkeypatch):
    monkeypatch.setattr(handlers, "_apply", lambda obj, owner: pytest.fail("must not apply"))
    patch = Patch()
    with pytest.raises(kopf.PermanentError):
        handlers.reconcile(name="chat-model", namespace="llm-platform", spec={"model": ""},
                           body=BODY, patch=patch, logger=logging.getLogger("test"))
    assert patch.status["phase"] == "Invalid"


def test_status_timer_reports_ready(monkeypatch):
    dep = SimpleNamespace(status=SimpleNamespace(ready_replicas=2))
    api = SimpleNamespace(read_namespaced_deployment=lambda name, ns: dep)
    monkeypatch.setattr(handlers.kubernetes.client, "AppsV1Api", lambda: api)
    patch = Patch()
    handlers.refresh_status(name="chat-model", namespace="llm-platform", spec={"replicas": 2},
                            status={"phase": "Pending"}, patch=patch)
    assert patch.status["phase"] == "Ready" and patch.status["readyReplicas"] == 2


def test_status_timer_skips_invalid_objects(monkeypatch):
    monkeypatch.setattr(handlers.kubernetes.client, "AppsV1Api", lambda: pytest.fail("no API call"))
    patch = Patch()
    handlers.refresh_status(name="x", namespace="ns", spec={}, status={"phase": "Invalid"}, patch=patch)
    assert patch.status == {}
