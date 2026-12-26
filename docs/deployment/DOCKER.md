# Docker Deployment

Run Token Saver 5000 as a Docker container for easy deployment and isolation.

> **Production Kubernetes Deployment:** For production environments, see [deployment/kubernetes/README.md](../../deployment/kubernetes/README.md).

## Quick Start

```bash
# Build the multi-stage Docker image
docker build -t token-saver-5000:latest .

# Run in stdio mode (this is what an MCP client starts for you, see below)
docker run -i --rm \
  -v token-saver-data:/data \
  token-saver-5000:latest

```

The server talks MCP over stdin and stdout, and exits when stdin closes, so always pass `-i`.

The runtime image carries the [license](../../LICENSE), [attribution notices](../../NOTICE) and [production use guide](../../COMMERCIAL.md) in `/app`. Inspect them offline with `docker run --rm --network none token-saver-5000:latest cat /app/LICENSE /app/NOTICE /app/COMMERCIAL.md`.

## MCP over HTTP

For clients that cannot start the container themselves, run it as a service. Clients need a token:

```bash
export MCP_HTTP_TOKEN="$(openssl rand -hex 32)"
```

```bash
docker run -d \
  --name token-saver-mcp \
  -e MCP_TRANSPORT=http \
  -e MCP_HTTP_TOKEN \
  -p 127.0.0.1:8000:8000 \
  -v token-saver-data:/data \
  token-saver-5000:latest
```

```bash
claude mcp add --transport http token-saver http://localhost:8000/mcp \
  --header "Authorization: Bearer $MCP_HTTP_TOKEN"
```

- Everyone who has the token can read, change and delete all documents.
- The connection is not encrypted. `-p 127.0.0.1:8000:8000` allows this computer only; for others,
  put a proxy with TLS in front of it.
- Tools that take a path refuse it, because clients send text instead. To let them read files,
  mount a directory and set `MCP_HTTP_FILES_DIR` to its path in the container.
- Run one container per volume. Two would overwrite each other's documents.

## Claude Desktop Integration

**Add to your Claude Desktop config:**

**macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
**Windows:** `%APPDATA%\Claude\claude_desktop_config.json`
**Linux:** `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "token-saver": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "-v", "token-saver-data:/data", "token-saver-5000:latest"]
    }
  }
}
```

Restart Claude Desktop and confirm that `ingest_context` appears in the connected server’s [tool list](../reference/MCP_TOOL_COUNTS.md).

## Docker Image Features

The multi-stage Dockerfile provides:

- **Security:** Non-root user (uid 1000), read-only filesystem support, dropped capabilities
- **Multi-stage build** with separate build and runtime stages
- **Hybrid Deployment:** MCP over stdin and stdout, or over HTTP
- **Health Checks:** Built-in health check for liveness probe (when HTTP_ENABLED=true)
- **Model Caching:** Pre-downloads sentence-transformers model during build

### Environment Variables

- `MCP_TRANSPORT` (default: stdio) - `http` serves MCP at `/mcp` on port 8000
- `MCP_HTTP_TOKEN` (required for `http`) - Token that clients send, at least 32 characters
- `MCP_HTTP_HOST` (default: 0.0.0.0), `MCP_HTTP_PORT` (default: 8000) - Address of the MCP endpoint
- `MCP_HTTP_FILES_DIR` (default: none) - The only directory whose files tools may read over HTTP
- `HTTP_ENABLED` (default: false) - Enable HTTP server for health checks and metrics
- `HTTP_HOST` (default: 0.0.0.0) - HTTP server bind address
- `HTTP_PORT` (default: 8080) - HTTP server port
- `GOTCONTEXT_DATA_DIR` (default: /data) - Directory for all stored data

### Build Options

```bash
# Standard build
docker build -t token-saver-5000:latest .

# Build with custom tag
docker build -t token-saver-5000:v0.7.0 .

# Multi-platform build (requires buildx)
docker buildx build --platform linux/amd64,linux/arm64 -t token-saver-5000:latest .
```

## Persistent Storage

Data persists in the `token-saver-data` volume:
- Compressed documents
- Version history
- File sync metadata
- AFM dialogue state

To reset: `docker volume rm token-saver-data`

A mounted host directory must be writable for user id 1000, which the server runs as.

## Troubleshooting

**Container won't start:**
```bash
docker logs token-saver-mcp
```

**Model download fails:**
- Only the build needs internet access. The image contains the embedding model and the
  tokenizer vocabulary.

**Memory issues:**
- Default: 2GB limit in docker-compose.yml
- Increase for large document sets (>1000 docs)

## Production Deployment

> **Recommended:** For production Kubernetes deployments, see [deployment/kubernetes/README.md](../../deployment/kubernetes/README.md).

### Docker Standalone Production

For standalone Docker production deployments:

```bash
# MCP on port 8000, health checks and metrics on port 8080
docker run -d \
  --name token-saver-mcp \
  --restart unless-stopped \
  -e MCP_TRANSPORT=http \
  -e MCP_HTTP_TOKEN \
  -e HTTP_ENABLED=true \
  -p 127.0.0.1:8000:8000 \
  -p 127.0.0.1:8080:8080 \
  -v /opt/token-saver/data:/data \
  --memory="2g" \
  --cpus="1.0" \
  --read-only \
  --tmpfs /tmp \
  --security-opt=no-new-privileges \
  token-saver-5000:latest
```

**Health Check Endpoints:**
- `GET /health/liveness` - Always returns 200 if container is running
- `GET /health/readiness` - Returns 200 if all components healthy, 503 if unhealthy
- `GET /health/diagnostics` - Detailed performance metrics and resource usage
- `GET /metrics` - Prometheus metrics in text format

**Monitoring:**
```bash
# Check health
curl http://localhost:8080/health/readiness

# View metrics
curl http://localhost:8080/metrics
```
