"""kopf handlers: reconcile InferenceService objects into a vLLM Deployment and Service.

Run in-cluster (see the Helm chart) or locally against a kubeconfig:
    kopf run operator/llm_operator/handlers.py --all-namespaces
"""
from __future__ import annotations

import kopf
import kubernetes
from kubernetes.client.rest import ApiException

from llm_operator import resources as r


@kopf.on.startup()
def configure(settings: kopf.OperatorSettings, **_):
    settings.persistence.finalizer = f"{r.GROUP}/finalizer"
    settings.posting.level = 20  # INFO events on the custom resource
    try:
        kubernetes.config.load_incluster_config()
    except kubernetes.config.ConfigException:
        kubernetes.config.load_kube_config()


def _apply(obj: dict, owner: dict) -> None:
    """Create the object, or patch it when it already exists (server-side merge)."""
    kopf.adopt(obj, owner=owner)   # owner reference: deleting the CR garbage-collects children
    ns, name, kind = obj["metadata"]["namespace"], obj["metadata"]["name"], obj["kind"]
    if kind == "Deployment":
        api = kubernetes.client.AppsV1Api()
        create, patch = api.create_namespaced_deployment, api.patch_namespaced_deployment
    else:
        api = kubernetes.client.CoreV1Api()
        create, patch = api.create_namespaced_service, api.patch_namespaced_service
    try:
        create(namespace=ns, body=obj)
    except ApiException as exc:
        if exc.status != 409:
            raise
        patch(name=name, namespace=ns, body=obj)


@kopf.on.create(r.GROUP, r.VERSION, r.PLURAL)
@kopf.on.update(r.GROUP, r.VERSION, r.PLURAL, field="spec")
@kopf.on.resume(r.GROUP, r.VERSION, r.PLURAL)
def reconcile(name, namespace, spec, body, patch, logger, **_):
    try:
        deployment = r.build_deployment(name, namespace, dict(spec))
    except r.SpecError as exc:
        patch.status["phase"] = "Invalid"
        patch.status["message"] = str(exc)
        raise kopf.PermanentError(str(exc))  # no retry until the spec changes
    _apply(deployment, owner=body)
    _apply(r.build_service(name, namespace), owner=body)
    patch.status["phase"] = "Pending"
    patch.status["message"] = ""
    patch.status["endpoint"] = r.endpoint(name, namespace)
    logger.info("Applied vllm-%s for model %s", name, spec.get("model"))


@kopf.timer(r.GROUP, r.VERSION, r.PLURAL, interval=30.0, initial_delay=10.0, idle=10.0)
def refresh_status(name, namespace, spec, status, patch, **_):
    if status.get("phase") == "Invalid":
        return
    try:
        dep = kubernetes.client.AppsV1Api().read_namespaced_deployment(f"vllm-{name}", namespace)
    except ApiException as exc:
        if exc.status == 404:
            patch.status["phase"] = "Pending"
            return
        raise
    desired = spec.get("replicas", r.DEFAULTS["replicas"])
    new = r.compute_status(name, namespace, desired, dep.status.ready_replicas)
    for key, value in new.items():
        if status.get(key) != value:
            patch.status[key] = value
