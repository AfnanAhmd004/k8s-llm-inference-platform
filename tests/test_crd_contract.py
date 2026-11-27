"""The CRD schema, its defaults and the operator's validation must agree."""
from pathlib import Path

import jsonschema
import pytest
import yaml

from llm_operator import resources as r

ROOT = Path(__file__).resolve().parents[1]
CRD = yaml.safe_load((ROOT / "charts/llm-platform/crds/inferenceservices.yaml").read_text())
VERSION = CRD["spec"]["versions"][0]
SPEC_SCHEMA = VERSION["schema"]["openAPIV3Schema"]["properties"]["spec"]


def test_crd_identity_matches_operator():
    assert CRD["spec"]["group"] == r.GROUP
    assert VERSION["name"] == r.VERSION
    assert CRD["spec"]["names"]["plural"] == r.PLURAL
    assert CRD["spec"]["names"]["kind"] == r.KIND
    assert CRD["metadata"]["name"] == f"{r.PLURAL}.{r.GROUP}"


def test_crd_and_operator_defaults_agree():
    props = SPEC_SCHEMA["properties"]
    for key in ("replicas", "gpusPerReplica", "dtype", "gpuMemoryUtilization"):
        assert props[key]["default"] == r.DEFAULTS[key], key
    assert set(props["dtype"]["enum"]) == r.DTYPES
    assert set(props["quantization"]["enum"]) == r.QUANTIZATIONS


def test_every_operator_field_is_in_the_schema():
    assert set(r.DEFAULTS) | {"model", "servedModelName", "quantization", "maxModelLen",
                              "hfTokenSecret"} <= set(SPEC_SCHEMA["properties"])


def test_scale_subresource_points_at_replicas():
    scale = VERSION["subresources"]["scale"]
    assert scale["specReplicasPath"] == ".spec.replicas"
    assert scale["statusReplicasPath"] == ".status.readyReplicas"


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.yaml")))
def test_examples_pass_schema_and_operator(path):
    obj = yaml.safe_load(path.read_text())
    jsonschema.validate(obj["spec"], SPEC_SCHEMA)
    r.build_deployment(obj["metadata"]["name"], obj["metadata"]["namespace"], obj["spec"])


def test_chart_default_values_pass_schema_and_operator():
    values = yaml.safe_load((ROOT / "charts/llm-platform/values.yaml").read_text())
    for svc in values["inferenceServices"]:
        spec = {k: v for k, v in svc.items() if k != "name"}
        jsonschema.validate(spec, SPEC_SCHEMA)
        r.build_deployment(svc["name"], "llm-platform", spec)
