# Kubernetes Manifest Summary - Token Saver 5000

See [README.md](README.md) for the description of every file, the settings and the commands.

## Deployment Architecture

```
MCP clients ──TLS──> Ingress (your own) ──┐
                                          │  bearer token
Pods in labelled namespaces ──────────────┤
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
│  NetworkPolicy: MCP from labelled namespaces, 8080 from       │
│                 monitoring; outgoing only DNS, public HTTPS   │
└───────────────────────────────────────────────────────────────┘
      ^
      └── Prometheus (optional): ServiceMonitor and PrometheusRule
```
