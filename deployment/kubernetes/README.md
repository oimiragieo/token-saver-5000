# Kubernetes deployment

These manifests run the Token Saver 5000 MCP server in Kubernetes. MCP clients connect over HTTP. This page is for administrators of a cluster. [Deployment](../../docs/deployment/DEPLOYMENT.md) describes the settings, limits, backup and upgrades that apply to every installation.

## Overview

- **MCP over HTTP** at `/mcp` on port 8000, protected by a bearer token
- **One pod with a persistent volume.** Documents are held in memory and in files, so several pods
  would return different results. Updates and restarts interrupt the service for a short time. Documents
  are kept
- **Health checks and metrics** on port 8080, without authentication, for use inside the cluster only
- **Security**: non-root, read-only root filesystem, no Kubernetes API access, network policy
- **Optional monitoring** with the Prometheus Operator

> **Everyone who has the token can read, change and delete all documents.** `workspace_id`,
> `user_id` and similar tool arguments organize documents. They do not protect them. Run one
> deployment for each group of people who may not see each other's documents.

## Prerequisites

- Kubernetes 1.23 or later with a default storage class, and `kubectl`
- A network plugin that enforces NetworkPolicy, otherwise the network policy has no effect
- For access from outside the cluster: an Ingress controller with TLS
- Optional: [Prometheus Operator](https://github.com/prometheus-community/helm-charts/tree/main/charts/kube-prometheus-stack)
  for `servicemonitor.yaml` and `prometheusrule.yaml`

## Quick start

Install Python 3. Set `IMAGE_DIGEST` to the digest of the image that you want to deploy, including the
prefix `sha256:`. The summary of a successful Build workflow shows it.

```bash
export IMAGE_DIGEST=sha256:<digest>
```

Then run `deployment/kubernetes/quickstart.sh`, or follow these steps from the repository root.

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

If an earlier Deployment has different selector labels, Kubernetes refuses the change. Remove it first.
The documents are kept:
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

The server does not encrypt connections. Use an Ingress with TLS. Otherwise, the token and all
documents can be read during the transfer. Example for the NGINX Ingress controller and cert-manager:

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: token-saver-5000
  namespace: token-saver-5000
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
    nginx.ingress.kubernetes.io/proxy-body-size: 4m       # The server accepts up to 4 MiB
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300" # Time for large documents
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

Label the namespace of the controller as a client, as shown above. Publish only `/mcp`, because the
health and metrics port has no authentication. Browsers cannot connect: the server refuses requests
with an `Origin` header.

## Manifest files

| File | Content |
|---|---|
| `namespace.yaml` | Namespace `token-saver-5000` |
| `configmap.yaml` | Settings of the server |
| `secret.yaml` | Template for the token, with examples for External Secrets and Sealed Secrets. Not applied by `kustomization.yaml` |
| `pvc.yaml` | Volume of 10 GiB for the documents |
| `deployment.yaml` | One pod with 1 to 2 GiB of memory and 0.5 to 2 CPU cores, and startup, liveness and readiness probes |
| `service.yaml` | Ports 8000 (MCP), 8080 (health) and 9090 (metrics), and a Service that resolves to the address of the pod |
| `networkpolicy.yaml` | MCP from this namespace and labeled ones, port 8080 from `monitoring` or `prometheus`. Outgoing traffic only to DNS and public HTTPS |
| `poddisruptionbudget.yaml` | Lets node drains move the pod |
| `hpa.yaml` | Limits the Deployment to one pod |
| `servicemonitor.yaml`, `prometheusrule.yaml` | Monitoring. Both files need the Prometheus Operator |
| `kustomization.yaml` | Applies everything except the Secret and the monitoring files |

`./validate.sh` checks the manifests against your cluster without changing it.

## Configuration

| Variable | Value | Description |
|----------|-------|-------------|
| `MCP_TRANSPORT` | `http` | Serve MCP over HTTP instead of stdin and stdout |
| `MCP_HTTP_HOST`, `MCP_HTTP_PORT` | `0.0.0.0`, `8000` | Address of the MCP endpoint |
| `MCP_HTTP_TOKEN` | from the Secret | Token that clients send, with at least 32 characters |
| `HTTP_ENABLED` | `true` | Serve health checks and metrics |
| `HTTP_HOST`, `HTTP_PORT` | `0.0.0.0`, `8080` | Address of health checks and metrics |
| `GOTCONTEXT_DATA_DIR` | `/data` | Where documents are saved |

[`.env.example`](../../.env.example) lists all settings. Restart the pod after a change:
`kubectl rollout restart deployment/token-saver-5000 -n token-saver-5000`

**Files.** Tools that take a path refuse it, because clients send text instead. To let them read
files from a mounted volume, set `MCP_HTTP_FILES_DIR` to its path.

**Replace the token.** Delete and create the Secret again, then restart the pod.

**More capacity.** Raise the limits in `deployment.yaml`. Do not add replicas.

**Image version.** `scripts/render_release.py` replaces the placeholder in `deployment.yaml` with the
image of `IMAGE_DIGEST`. It uses the repository in `GITHUB_REPOSITORY`, or
`oimiragieo/token-saver-5000` when this variable is not set.

## Production checklist

- [ ] Verify the selected build digest
- [ ] Create the token with a secret manager, and give it only to people who may see all documents
- [ ] Publish `/mcp` through TLS only, and nothing on port 8080
- [ ] Check that your network plugin enforces the network policy
- [ ] Back up the volume `token-saver-5000-data`
- [ ] Apply the monitoring files, and test that alerts arrive

## Monitoring

With the Prometheus Operator, apply the monitoring files:

```bash
kubectl apply -f deployment/kubernetes/servicemonitor.yaml -f deployment/kubernetes/prometheusrule.yaml
```

The rules cover the availability and restarts of the pod, its use of CPU and memory, failed and slow
tool calls, and the free space of the volume. Compare the limits with your own use before you rely on the alerts.
Rules for the pod and the volume need the metrics of kube-state-metrics and the kubelet.

[Monitoring](../../docs/deployment/DEPLOYMENT.md#monitoring) describes the health checks and the
metrics of the server.

## Troubleshooting

### The pod does not start

```bash
kubectl describe pod -n token-saver-5000 -l app=token-saver-5000
kubectl logs -n token-saver-5000 -l app=token-saver-5000 --tail=100
```

| Status or message | Action |
|---|---|
| `CreateContainerConfigError` | The Secret is missing. See [Quick start](#quick-start) |
| `MCP_HTTP_TOKEN must have at least 32 characters` | Create the Secret again with a longer token |
| `ImagePullBackOff` or `InvalidImageName` | Check `IMAGE_DIGEST`, and `imagePullSecrets` for a private registry |
| `Pending` | Set `storageClassName` in `pvc.yaml` when the cluster has no default storage class. Otherwise, check the free resources with `kubectl describe node` |

### Clients cannot connect

| Symptom | Cause |
|---|---|
| `401 Unauthorized` | The token is missing or wrong, or the pod was not restarted after the token changed |
| `403` | The request has an `Origin` header, so it comes from a browser |
| `413` | The request is larger than 4 MiB |
| Timeout inside the cluster | The namespace of the client has no label for the network policy |

### Tool calls fail

```bash
kubectl logs -n token-saver-5000 -l app=token-saver-5000 --tail=1000 | grep tool_handler_error
```

Each entry contains the name of the tool and the message that the client received. The metric
`tool_calls_total` counts the calls of each tool by `status`.

### The server is slow or runs out of resources

- Compare `active_documents` with its earlier values. All documents stay in memory until a client
  deletes them with `delete_document`.
- Find slow tools with the metric `tool_call_duration_seconds`.
- Raise the limits in `deployment.yaml` or the size of the volume in `pvc.yaml`, and adjust
  `prometheusrule.yaml` to the new limits. A volume can only grow when its storage class allows it.

### Prometheus does not show the server

```bash
kubectl get servicemonitor,prometheusrule -n token-saver-5000
```

- Compare the label `prometheus: kube-prometheus` of both resources with the selectors of your
  Prometheus installation.
- Check that the namespace of Prometheus is `monitoring` or `prometheus`, or change the network policy.
- Check that the service account of Prometheus may read Services and Endpoints in the namespace
  `token-saver-5000`.
- When alerts are active in Prometheus but do not arrive, check the routes of Alertmanager.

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

## Related pages

- [Upgrade and rollback](../../docs/deployment/DEPLOYMENT.md#upgrading)
- [Security](../../docs/deployment/SECURITY.md)
- [Overview diagram](MANIFEST_SUMMARY.md)
