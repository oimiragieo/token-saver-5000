# Docker

This page describes how to build and run the server as a container, either started by an MCP client or as a service that clients reach over HTTP. For a cluster, use the [Kubernetes manifests](../../deployment/kubernetes/README.md).

## Build the image

You need Docker and a checkout of the repository. Only the build needs internet access. The image contains the embedding model and the tokenizer vocabulary.

```bash
docker build -t token-saver-5000:latest .
```

For several platforms, use Buildx:

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t token-saver-5000:latest .
```

The image has these properties:

- The server runs as the user `mcp` with the user ID 1000.
- The embedding model runs with ONNX Runtime. PyTorch is not included.
- All data is stored in `/data`.
- The root file system can be read-only when `/tmp` is writable.
- The [license](../../LICENSE), [notices](../../NOTICE) and [production use guide](../../COMMERCIAL.md) are in `/app`.

The Python packages are installed in the exact versions of [`requirements-docker-runtime.txt`](../../requirements-docker-runtime.txt), and `pip` compares the hash of each file. The [input file](../../requirements-docker-runtime.in) contains the command that updates the versions.

The image does not contain the package manager `pip` or the optional extras. It therefore stores documents as JSON, cannot create HTML graphs and does not export traces.

## Use with an MCP client

With standard input and output, the client starts a container for each session. Add this entry to the configuration of the client:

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

Claude Desktop reads this configuration from the following files:

| Platform | File |
| --- | --- |
| macOS | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |
| Linux | `~/.config/Claude/claude_desktop_config.json` |

Restart the client and check that `ingest_context` appears in the [tool list](../reference/MCP_TOOL_COUNTS.md). The option `-i` is required, because the server stops when its standard input closes. Do not start two clients at the same time with the same volume, because their containers overwrite each other's data.

Tools that read files see only the file system of the container. Send text instead, or mount a directory, for example with `-v /home/user/project:/projects:ro`, and add `-e GOTCONTEXT_ALLOWED_DIRS=/projects`.

## MCP over HTTP

For clients that cannot start the container, run it as a service. Create a token:

```bash
export MCP_HTTP_TOKEN="$(openssl rand -hex 32)"
```

Start the server:

```bash
docker run -d \
  --name token-saver-mcp \
  --restart unless-stopped \
  -e MCP_TRANSPORT=http \
  -e MCP_HTTP_TOKEN \
  -p 127.0.0.1:8000:8000 \
  -v token-saver-data:/data \
  token-saver-5000:latest
```

Connect a client, for example Claude Code:

```bash
claude mcp add --transport http token-saver http://localhost:8000/mcp \
  --header "Authorization: Bearer $MCP_HTTP_TOKEN"
```

- Everyone who has the token can read, change and delete all documents.
- The connection is not encrypted. `-p 127.0.0.1:8000:8000` accepts connections from this computer only. For other computers, use a proxy with TLS.
- Tools that take a path refuse it. To let them read files, mount a directory and set `MCP_HTTP_FILES_DIR` to its path in the container.
- Run one container for each volume.

Read [MCP over HTTP](SECURITY.md#mcp-over-http) before you share the server.

## Health checks and metrics

Set `HTTP_ENABLED=true` and publish port 8080 on a private address to use the [health checks and metrics](DEPLOYMENT.md#monitoring). The health check of the image tests `/health/liveness` when this setting is on. The following example also restricts the container:

```bash
docker run -d \
  --name token-saver-mcp \
  --restart unless-stopped \
  -e MCP_TRANSPORT=http \
  -e MCP_HTTP_TOKEN \
  -e HTTP_ENABLED=true \
  -p 127.0.0.1:8000:8000 \
  -p 127.0.0.1:8080:8080 \
  -v token-saver-data:/data \
  --memory=2g \
  --cpus=1.0 \
  --read-only \
  --tmpfs /tmp \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  token-saver-5000:latest
```

```bash
curl http://localhost:8080/health/readiness
```

Port 8080 needs no token. Do not make it available to other networks.

## Docker Compose

[`docker-compose.yml`](../../docker-compose.yml) builds the image, creates the volume and limits the container to 4 GB of memory and 2 processors. It uses standard input and output. To use HTTP, remove the comment signs from the settings for `MCP_TRANSPORT`, `MCP_HTTP_TOKEN` and the ports.

## Settings in the image

The image changes these defaults. [Configuration](DEPLOYMENT.md#configuration) describes all important settings.

| Variable | Value |
| --- | --- |
| `GOTCONTEXT_DATA_DIR` | `/data` |
| `EMBEDDING_TIER` | `onnx` |
| `MCP_HTTP_HOST` | `0.0.0.0` |
| `HTTP_HOST` | `0.0.0.0` |

## Data

The volume `token-saver-data` contains the documents, versions, exported dialogue histories and other files described in the [storage overview](../reference/ARCHITECTURE.md#storage). A mounted host directory must be writable for the user ID 1000. For backups and upgrades, see [Backup](DEPLOYMENT.md#backup) and [Upgrading](DEPLOYMENT.md#upgrading).

To delete all data permanently, remove the container and run `docker volume rm token-saver-data`.

## Problems

| Symptom | Solution |
| --- | --- |
| The container stops immediately | With standard input and output, pass `-i`. Otherwise read `docker logs token-saver-mcp` |
| `MCP_HTTP_TOKEN must have at least 32 characters` | Export the variable in the same shell before `docker run` |
| Permission errors for `/data` | Make the mounted directory writable for the user ID 1000 |
| The container is stopped for memory use | Increase the memory limit or delete documents. All documents are kept in memory |

More solutions are in [Troubleshooting](../guides/TROUBLESHOOTING.md).
