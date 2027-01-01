# Overview of the Kubernetes deployment

This diagram shows the resources that the manifests create and the connections that the network policy allows. The [Kubernetes guide](README.md) describes the files, settings and commands.

```
MCP clients ──TLS──> Ingress (your own) ──┐
                                          │  bearer token
Pods in labeled namespaces ───────────────┤
                                          v
┌─ Namespace: token-saver-5000 ─────────────────────────────────┐
│                                                               │
│  Service token-saver-5000                                     │
│    8000 MCP (/mcp)    8080 health    9090 metrics             │
│                          │                                    │
│                          v                                    │
│  Deployment token-saver-5000: exactly 1 pod                   │
│    settings: ConfigMap token-saver-5000-config                │
│    token:    Secret token-saver-5000-secrets (create it once) │
│    /data:    PersistentVolumeClaim token-saver-5000-data      │
│                                                               │
│  NetworkPolicy: MCP from labeled namespaces, 8080 from        │
│                 monitoring; outgoing only DNS, public HTTPS   │
└───────────────────────────────────────────────────────────────┘
      ^
      └── Prometheus (optional): ServiceMonitor and PrometheusRule
```
