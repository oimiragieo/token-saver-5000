# Kubernetes Deployment for Token Saver 5000

These manifests run the Token Saver 5000 MCP server in Kubernetes. MCP clients connect over HTTP.

## Overview

- **MCP over HTTP** at `/mcp` on port 8000, protected by a bearer token
- **One pod with a persistent volume.** Documents are held in memory and in files, so several pods
  would answer differently. Updates and restarts interrupt the service for some seconds; documents
  are kept
- **Health checks and metrics** on port 8080, without authentication, for use inside the cluster only
- **Security**: non-root, read-only root filesystem, no Kubernetes API access, network policy
- **Optional monitoring** with the Prometheus Operator

> **Everyone who has the token can read, change and delete all documents.** `workspace_id`,
> `user_id` and similar tool arguments organise documents; they do not protect them. Run one
> deployment for each group of people who may not see each other's documents.

## Prerequisites

- Kubernetes 1.23+ with a default storage class, and `kubectl`
- A network plugin that enforces NetworkPolicy, otherwise the network policy has no effect
- For access from outside the cluster: an Ingress controller with TLS
- Optional: [Prometheus Operator](https://github.com/prometheus-community/helm-charts/tree/main/charts/kube-prometheus-stack)
  for `servicemonitor.yaml` and `prometheusrule.yaml`

## Quick Start

Install Python 3 and export `IMAGE_DIGEST` from a successful Build. Use the full
SHA-256 digest including the `sha256:` prefix. Run `deployment/kubernetes/quickstart.sh`
or follow these steps from the repository root.

```bash
kubectl apply -f deployment/kubernetes/namespace.yaml
```

```bash
kubectl create secret generic token-saver-5000-secrets \
  --namespace token-saver-5000 --from-literal=mcp-token="$(openssl rand -hex 32)"
```

```bash
set -o pipefail
kubectl kustomize deployment/kubernetes | python3 scripts/render_release.py | kubectl apply -f -
```

```bash
kubectl rollout status deployment/token-saver-5000 -n token-saver-5000
```

The Secret is not part of `kustomization.yaml`, so applying again never replaces the token. Without
it, the pod waits with the status `CreateContainerConfigError`.

If you applied the manifests before they could run a server, first remove that Deployment, because
Kubernetes cannot change its selector:
`kubectl delete deployment token-saver-5000 -n token-saver-5000`

### Connect a client

Show the token:

```bash
kubectl get secret token-saver-5000-secrets -n token-saver-5000 \
  -o jsonpath='{.data.mcp-token}' | base64 -d
```

Make the server available on your computer:

```bash
kubectl port-forward -n token-saver-5000 svc/token-saver-5000 8000:8000
```

Connect, for example with Claude Code:

```bash
claude mcp add --transport http token-saver http://localhost:8000/mcp \
  --header "Authorization: Bearer <token>"
```

Inside the cluster, the address is `http://token-saver-5000.token-saver-5000:8000/mcp`. The network
policy admits pods in the namespace `token-saver-5000` and in namespaces with this label:

```bash
kubectl label namespace <client-namespace> token-saver-5000/client=true
```

### Access from outside the cluster

The server does not encrypt. Put an Ingress with TLS in front of it, or the token and all documents
can be read on the way. Example for the NGINX Ingress controller and cert-manager:

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: token-saver-5000
  namespace: token-saver-5000
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
    nginx.ingress.kubernetes.io/proxy-body-size: 4m       # The server accepts up to 4 MiB
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300" # Large documents take a while
spec:
  ingressClassName: nginx
  tls:
  - hosts:
    - token-saver.example.com
    secretName: token-saver-tls
  rules:
  - host: token-saver.example.com
    http:
      paths:
      - path: /mcp
        pathType: Exact
        backend:
          service:
            name: token-saver-5000
            port:
              name: mcp
```

Label the namespace of the controller as a client, as shown above. Publish only `/mcp`: the health
and metrics port has no authentication. Browsers cannot connect; the server refuses requests with
an `Origin` header.

## Manifest Files

| File | Content |
|---|---|
| `namespace.yaml` | Namespace `token-saver-5000` |
| `configmap.yaml` | Settings of the server |
| `secret.yaml` | Template for the token, with examples for External Secrets and Sealed Secrets. Not applied by `kustomization.yaml` |
| `pvc.yaml` | 10 GB volume for the documents |
| `deployment.yaml` | One pod; 1-2 GB memory, 0.5-2 CPU; startup, liveness and readiness probes |
| `service.yaml` | Ports 8000 (MCP), 8080 (health) and 9090 (metrics), and a headless Service for debugging |
| `networkpolicy.yaml` | MCP from this namespace and labelled ones, port 8080 from `monitoring` or `prometheus`; outgoing only DNS and public HTTPS |
| `poddisruptionbudget.yaml` | Lets node drains move the pod |
| `hpa.yaml` | Limits the Deployment to one pod |
| `servicemonitor.yaml`, `prometheusrule.yaml` | Monitoring; need the Prometheus Operator |
| `kustomization.yaml` | Applies everything except the Secret and the monitoring files |

`./validate.sh` checks the manifests against your cluster without changing it.

## Configuration

| Variable | Value | Description |
|----------|-------|-------------|
| `MCP_TRANSPORT` | `http` | Serve MCP over HTTP instead of stdin and stdout |
| `MCP_HTTP_HOST`, `MCP_HTTP_PORT` | `0.0.0.0`, `8000` | Address of the MCP endpoint |
| `MCP_HTTP_TOKEN` | from the Secret | Token that clients send; at least 32 characters |
| `HTTP_ENABLED` | `true` | Serve health checks and metrics |
| `HTTP_HOST`, `HTTP_PORT` | `0.0.0.0`, `8080` | Address of health checks and metrics |
| `GOTCONTEXT_DATA_DIR` | `/data` | Where documents are saved |

[`.env.example`](../../.env.example) lists all settings. Restart the pod after a change:
`kubectl rollout restart deployment/token-saver-5000 -n token-saver-5000`

**Files.** Tools that take a path refuse it, because clients send text instead. To let them read
files from a mounted volume, set `MCP_HTTP_FILES_DIR` to its path.

**Replace the token.** Delete and create the Secret again, then restart the pod.

**More capacity.** Raise the limits in `deployment.yaml`; do not add replicas.

**Image version.** Use the digest printed in the successful Build summary. The renderer
uses the GitHub repository `GITHUB_REPOSITORY` when set and otherwise uses
`oimiragieo/token-saver-5000`. The raw manifest contains a placeholder.

## Production Checklist

- [ ] Verify the selected build digest
- [ ] Create the token with a secret manager, and give it only to people who may see all documents
- [ ] Publish `/mcp` through TLS only, and nothing on port 8080
- [ ] Check that your network plugin enforces the network policy
- [ ] Back up the volume `token-saver-5000-data`
- [ ] Apply the monitoring files, and test that alerts arrive

## Monitoring

```bash
kubectl apply -f deployment/kubernetes/servicemonitor.yaml -f deployment/kubernetes/prometheusrule.yaml
```

## Troubleshooting

### Pods Not Starting

```bash
# Check pod events
kubectl describe pod -n token-saver-5000 -l app=token-saver-5000

# Check logs
kubectl logs -n token-saver-5000 -l app=token-saver-5000 --tail=100

# Common issues:
# - Image pull errors: Check image name and imagePullSecrets
# - Resource limits: Check node resources with kubectl describe node
# - CreateContainerConfigError: The Secret is missing, see Quick Start
# - "MCP_HTTP_TOKEN must have at least 32 characters": The token in the Secret is too short
# - Pending: No default storage class; set storageClassName in pvc.yaml
```

### Clients Cannot Connect

| Symptom | Cause |
|---|---|
| `401 Unauthorized` | The token is missing or wrong, or the pod was not restarted after it changed |
| `403` | The request has an `Origin` header, so it comes from a browser |
| Timeout inside the cluster | The client's namespace is not labelled for the network policy |
| `413` | The request is larger than 4 MiB |

### Prometheus Not Scraping

```bash
# Check ServiceMonitor
kubectl get servicemonitor -n token-saver-5000

# Check Prometheus targets (Prometheus UI)
# Navigate to Status > Targets, search for "token-saver-5000"

# Common issues:
# - ServiceMonitor label mismatch: Verify prometheus: kube-prometheus label
# - Service port name mismatch: Ensure port names match between Service and ServiceMonitor
# - Prometheus RBAC: Verify Prometheus ServiceAccount has RBAC to discover ServiceMonitors
```

### Alerts Not Firing

```bash
# Check PrometheusRule
kubectl get prometheusrule -n token-saver-5000

# Check Prometheus rules (Prometheus UI)
# Navigate to Status > Rules, search for "token-saver-5000"

# Check AlertManager (AlertManager UI)
# Verify alerts are routing to correct receivers

# Common issues:
# - PrometheusRule label mismatch: Verify prometheus: kube-prometheus label
# - Alert expression errors: Check Prometheus logs for evaluation errors
# - AlertManager routing: Verify alertmanager.yaml configuration
```

## Monitoring Dashboards

### Grafana Dashboard

Import pre-built Grafana dashboard for Token Saver 5000:

1. Navigate to Grafana UI
2. Click **+ > Import**
3. Use dashboard ID: **15759** (Kubernetes Pod Monitoring)
4. Customize panels with Token Saver 5000 metrics:
   - `compression_ratio`
   - `compression_latency_seconds`
   - `cache_hit_ratio`
   - `errors_total`

### Key Metrics to Monitor

| Metric | Description | Good Value |
|--------|-------------|------------|
| `compression_ratio` | Token reduction ratio | > 0.7 (70%) |
| `compression_latency_seconds` | P95 compression latency | < 0.5s (500ms) |
| `cache_hit_ratio` | Embedding cache hit rate | > 0.6 (60%) |
| `errors_total` | Total error count | < 10/min |
| `kube_pod_status_ready` | Pod readiness status | 1 (ready) |
| `container_memory_working_set_bytes` | Memory usage | < 1.8GB (90% of limit) |
| `container_cpu_usage_seconds_total` | CPU usage rate | < 1.8 cores (90% of limit) |

## Cleanup

Remove the application, but keep the documents and the token:

```bash
kubectl delete deployment,service,hpa,pdb,networkpolicy,configmap \
  -n token-saver-5000 -l app=token-saver-5000
```

Remove everything, **including all documents**:

```bash
kubectl delete namespace token-saver-5000
```

## Support

For issues and questions:
- **GitHub Issues**: [token-saver-5000/issues](https://github.com/oimiragieo/token-saver-5000/issues)
- **Documentation**: [DEPLOYMENT.md](../../docs/deployment/DEPLOYMENT.md)
- **Runbooks**: [Upgrade and rollback](../../docs/deployment/DEPLOYMENT.md#upgrading)

## License

See [LICENSE](../../LICENSE) file.
