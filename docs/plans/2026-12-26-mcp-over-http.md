# MCP over HTTP Plan (OPS-001, part 2)

**Goal:** the Kubernetes manifests run a server that MCP clients can use.

**Cause:** the server speaks MCP over stdin and stdout only. Pods have no stdin, so it exits.

## Decisions

| Topic | Decision | Reason |
|---|---|---|
| Transport | Streamable HTTP from the `mcp` library, at `/mcp`, enabled with `MCP_TRANSPORT=http` | No new dependencies. stdio stays the default. |
| Sessions | None kept between requests | Tools name their document or `session_id` in the arguments, so clients survive a restart. |
| Authentication | One bearer token, `MCP_HTTP_TOKEN`; the server refuses to start without a long one | Everyone who holds it shares all documents: one server is one trust domain. Tenant ids in tool arguments are not authentication. |
| Browsers | Requests with an `Origin` header are refused | Required by the MCP specification against DNS rebinding; no browser client is supported. |
| Files | Tools read no local files, unless `MCP_HTTP_FILES_DIR` names a directory | A remote caller has no claim to the files of the machine that runs the server. |
| Port | 8000, separate from health and metrics on 8080 | The health port has no authentication and can stay inside the cluster. |
| Encryption | Not included; needs a TLS proxy such as an Ingress in front | |
| Replicas | Exactly one, with a persistent volume | Documents are held in memory and in local files, so two pods would answer differently. |

## Steps, each test-first

1. Ingest must not block other requests: chunking ran the model on the event loop, for 7.8 s with a
   300 KB document. Health checks time out after 5 s, so Kubernetes would restart the pod.
2. The HTTP endpoint and its settings (`src/mcp_http.py`), including a clean stop on SIGTERM.
3. The document lifecycle test runs over HTTP as well, locally and against the image in `build.yml`.
4. Manifests: one replica, a volume claim, the token from a Secret that `kubectl apply -k` never
   overwrites, a network policy without its allow-all rule, and only settings that are read.
5. `deploy.yml`: the image tag that the build publishes, and no check for two replicas.
6. Run the manifests in a real cluster (k3s): connect, restart the pod, find the document again.
