"""The Kubernetes manifests run a server that MCP clients can use, and keep its data."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from scripts.audit_env_example import collect_src_env_vars
from src.mcp_http import McpHttpSettings

MANIFESTS = Path(__file__).resolve().parents[1] / "deployment" / "kubernetes"


def load(name: str) -> dict:
    """Return the first object that a manifest file defines."""
    return next(yaml.safe_load_all((MANIFESTS / name).read_text(encoding="utf-8")))


@pytest.fixture
def settings() -> dict[str, str]:
    return load("configmap.yaml")["data"]


@pytest.fixture
def pod() -> dict:
    return load("deployment.yaml")["spec"]["template"]["spec"]


@pytest.fixture
def container(pod) -> dict:
    (container,) = pod["containers"]
    return container


def test_every_setting_is_read(settings):
    interpreter = {"PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE"}
    assert not set(settings) - collect_src_env_vars() - interpreter


def test_pods_serve_mcp_and_health_on_the_ports_that_are_published(settings, container):
    assert settings["MCP_TRANSPORT"] == "http"
    assert settings["HTTP_ENABLED"] == "true"
    assert settings["MCP_HTTP_HOST"] == settings["HTTP_HOST"] == "0.0.0.0"

    ports = {port["name"]: port["containerPort"] for port in container["ports"]}
    assert ports["mcp"] == int(settings["MCP_HTTP_PORT"])
    assert ports["http-health"] == int(settings["HTTP_PORT"])
    for probe in ("startupProbe", "livenessProbe", "readinessProbe"):
        assert container[probe]["httpGet"]["port"] == "http-health"

    published = {port["name"]: port["targetPort"] for port in load("service.yaml")["spec"]["ports"]}
    assert published["mcp"] == "mcp"
    assert set(published.values()) == set(ports)


def test_the_token_comes_from_a_secret_that_applying_never_overwrites(container, monkeypatch):
    (token,) = [entry for entry in container["env"] if entry["name"] == "MCP_HTTP_TOKEN"]
    reference = token["valueFrom"]["secretKeyRef"]
    template = load("secret.yaml")
    assert reference["name"] == template["metadata"]["name"]
    assert not reference.get("optional")
    assert "secret.yaml" not in load("kustomization.yaml")["resources"]

    # Without a change, the template gives no usable token, so the server does not start.
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    monkeypatch.setenv("MCP_HTTP_TOKEN", template["stringData"][reference["key"]])
    with pytest.raises(ValueError, match="MCP_HTTP_TOKEN"):
        McpHttpSettings.from_env()


def test_exactly_one_pod_owns_the_persistent_data(settings, pod, container):
    """Documents are held in memory and in local files, so two pods would give different answers."""
    deployment = load("deployment.yaml")["spec"]
    assert deployment["replicas"] == 1
    assert deployment["strategy"] == {"type": "Recreate"}, "a rolling update runs two at once"
    assert load("hpa.yaml")["spec"]["maxReplicas"] == 1

    (mount,) = [
        mount
        for mount in container["volumeMounts"]
        if mount["mountPath"] == settings["GOTCONTEXT_DATA_DIR"]
    ]
    (volume,) = [volume for volume in pod["volumes"] if volume["name"] == mount["name"]]
    claim = load("pvc.yaml")
    assert volume["persistentVolumeClaim"]["claimName"] == claim["metadata"]["name"]
    assert claim["spec"]["accessModes"] == ["ReadWriteOnce"]


def test_node_maintenance_is_not_blocked():
    budget = load("poddisruptionbudget.yaml")["spec"]
    assert budget.get("maxUnavailable") == 1 and "minAvailable" not in budget


def test_the_network_policy_names_every_source(settings):
    policy = load("networkpolicy.yaml")["spec"]
    sources = {}
    for rule in policy["ingress"]:
        assert rule.get("from"), "a rule without sources admits everyone"
        assert all(source for source in rule["from"])
        for port in rule["ports"]:
            sources[port["port"]] = rule["from"]
    assert set(sources) == {int(settings["MCP_HTTP_PORT"]), int(settings["HTTP_PORT"])}

    for rule in policy["egress"]:
        assert rule.get("to"), "a rule without destinations reaches internal services"


def test_kustomization_applies_everything_that_any_cluster_accepts():
    kustomization = load("kustomization.yaml")
    present = {path.name for path in MANIFESTS.glob("*.yaml")}
    needs_operator = {"servicemonitor.yaml", "prometheusrule.yaml"}
    assert set(kustomization["resources"]) == (
        present - {"kustomization.yaml", "secret.yaml"} - needs_operator
    )
    # commonLabels also changes selectors, including those of the network policy.
    assert "commonLabels" not in kustomization


def alert_rules() -> list[dict]:
    groups = load("prometheusrule.yaml")["spec"]["groups"]
    return [rule for group in groups for rule in group["rules"]]


def test_alerts_use_metrics_that_exist():
    from src.metrics import MetricsCollector

    own = {
        sample.name
        for family in MetricsCollector().registry.collect()
        for sample in [*family.samples, family]
    }
    cluster = ("kube_", "kubelet_", "container_")
    for rule in alert_rules():
        # A metric is the name before a selector. All expressions select the namespace.
        names = re.findall(r"([a-z_]+)\{", rule["expr"])
        assert names, rule["alert"]
        for name in names:
            if name == "up" or name.startswith(cluster):
                continue
            family = re.sub(r"_(bucket|count|sum|total)$", "", name)
            assert {name, family} & own, f"{rule['alert']} uses {name}"


def test_alerts_link_to_instructions_that_exist():
    repository = "https://github.com/oimiragieo/token-saver-5000/blob/main/"
    for rule in alert_rules():
        path, _, anchor = rule["annotations"]["runbook_url"].removeprefix(repository).partition("#")
        headings = re.findall(r"^#+ (.+)$", (MANIFESTS.parents[1] / path).read_text("utf-8"), re.M)
        assert anchor in {
            re.sub(r"[^\w\- ]", "", heading).lower().replace(" ", "-") for heading in headings
        }


def test_manifests_make_no_promises_about_savings():
    for path in MANIFESTS.iterdir():
        assert not re.search(r"\d+% token", path.read_text(encoding="utf-8")), path.name


def test_prometheus_reads_the_metrics_of_the_pod_once():
    monitor = load("servicemonitor.yaml")["spec"]
    documents = yaml.safe_load_all((MANIFESTS / "service.yaml").read_text(encoding="utf-8"))
    selected = [
        service["metadata"]["name"]
        for service in documents
        if monitor["selector"]["matchLabels"].items() <= service["metadata"]["labels"].items()
        for port in service["spec"]["ports"]
        if port["name"] in {endpoint["port"] for endpoint in monitor["endpoints"]}
    ]
    assert selected == ["token-saver-5000"]
