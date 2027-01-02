# Security policy

[Documentation](../README.md) · [Deployment](DEPLOYMENT.md) · [Multi-tenant deployment](SAAS_MULTI_TENANT.md)

This page is for the people who install, operate or assess Token Saver 5000. It states which versions are supported, what the server can reach, which controls exist, what they do not cover, and how to report a vulnerability.

## Supported versions

Security fixes are made in the latest release. Upgrade to it before you report a problem. Every version up to and including 0.6.0 contains the path traversal vulnerability described [below](#known-vulnerabilities) and must not be used.

| Version | Supported |
| --- | --- |
| Latest release | Yes |
| 0.6.1 and later | Upgrade to the latest release to receive fixes |
| 0.6.0 and earlier | No |

The package metadata classifies the project as beta software.

## Deployment model

The server is a process that runs with the file system permissions of the account that starts it. It can be reached in two ways:

- **Standard input and output (default).** An MCP client on the same machine starts the process. The server opens no MCP network port.
- **HTTP.** With `MCP_TRANSPORT=http`, clients connect over the network. Read [MCP over HTTP](#mcp-over-http) first.

Compression, search and storage run locally. The server makes outgoing requests only for the following purposes:

| Purpose | When |
| --- | --- |
| Download the embedding models from Hugging Face | On first use, unless the model is already cached or the ONNX image is used |
| Fetch a page | `ingest_context` with `file_url` |
| Read the product documentation | `gc_search_docs` and `gc_read_doc` |
| Export traces | OpenTelemetry OTLP export is enabled |

## MCP over HTTP

With `MCP_TRANSPORT=http`, the server accepts requests from the network. The following conditions apply:

- **One token, one group of people.** Everyone who has `MCP_HTTP_TOKEN` can read, change and delete all documents. `workspace_id`, `user_id` and similar arguments are chosen by the caller and do not protect data. Run a separate server for each group that must not see the others' documents.
- **No encryption.** Put a proxy with TLS in front of the server. The server listens on 127.0.0.1, unless `MCP_HTTP_HOST` names another address. The Docker image listens on all interfaces of the container.
- **No local files.** Tools that take a path refuse it, unless `MCP_HTTP_FILES_DIR` names a directory.
- **No browsers.** Requests with an `Origin` header are refused, which protects against DNS rebinding.
- **Separate health port.** `HTTP_PORT` (8080) needs no token. Do not publish it. Set `HTTP_METRICS_TOKEN` to require a token for `/metrics`.

The token must have at least 32 characters, and the server does not start with a shorter one. A wrong or missing token returns status 401 before the request body is read.

## Controls

| Area | Control | Source |
| --- | --- | --- |
| File access | Every path is resolved, including `..` and symbolic links, and must lie in an allowed directory. See [readable directories](#readable-directories). | [`path_validator.py`](../../src/path_validator.py) |
| File writes | Graph exports create new files with the expected extension in the export directory. They never overwrite a file. | [`export_paths.py`](../../src/export_paths.py) |
| Outgoing requests | `file_url` accepts HTTPS only. Private, loopback, link-local and metadata addresses are refused, the checked address is pinned for the connection, redirects are not followed and responses are limited to 10 MB. | [`url_fetcher.py`](../../src/url_fetcher.py) |
| Stored data | Documents are stored as JSON and NumPy data, without pickle. Pickle files of early versions are refused. Convert them with [`migrate_pickle.py`](../../scripts/migrate_pickle.py). | [`persistence.py`](../../src/persistence.py) |
| Resource use | Document size, document count and storage are limited. The registries kept in memory are bounded, and only the last 10 versions of a document are kept. Memory use is measured and reported, not limited. See [limits](DEPLOYMENT.md#limits). | [`resource_manager.py`](../../src/resource_manager.py), [`constants.py`](../../src/constants.py) |
| Input | Arguments are validated against the input schema of the tool before its handler runs. | [`router_binding.py`](../../src/semantic_modulator/app/router_binding.py), [`validation_hooks.py`](../../src/validation_hooks.py) |
| Credentials in text | Values that look like credentials are removed from log messages and from the originals that `filter_cli_output` keeps. | [`redaction.py`](../../src/redaction.py) |

### Readable directories

Over standard input and output, tools may read the working directory of the server and the home directory of the account. The following locations are refused even there:

- hidden files and directories at the top of the home directory, such as `~/.ssh` and `~/.aws`, unless the server was started inside one of them
- the server's own data directory

Set `GOTCONTEXT_ALLOWED_DIRS` to replace these defaults with your own list. Separate several absolute directories with `:` on Linux and macOS, or `;` on Windows. The server does not start if an entry does not exist. The data directory stays refused.

Over HTTP, only `MCP_HTTP_FILES_DIR` can be read. Without it, no local file can be read.

## Limits of these controls

- **Scope arguments are not access control.** `workspace_id`, `user_id`, `agent_id` and `session_id` organize documents. The caller chooses them. See [multi-tenant deployment](SAAS_MULTI_TENANT.md).
- **Data is not encrypted at rest.** Document text, embeddings, versions and dialogue histories are stored in the data directory as plain text. Use file system permissions and disk encryption.
- **ChromaDB can write fragments of deleted text.** `delete_document` removes the text, the embeddings and the index files of a document. ChromaDB fills unused parts of a new index file with data from the memory of the process, so the index of another document can contain up to a few hundred bytes of a deleted text. Use the default JSON storage if a deletion must be complete.
- **Redaction recognizes known patterns only.** A password in ordinary prose is not recognized. Ingested documents are stored unchanged and are not redacted.
- **Error messages can contain file paths.** Messages for a refused path name the attempted path and the allowed directories.
- **Documents are untrusted input.** Text, source code and images are parsed by the server and by third-party libraries. Run the server with an ordinary account or in the container, not as an administrator.
- **Returned text can contain instructions.** The server does not remove prompt injection from documents. The client and the person who uses it decide what to do with the content.
- **Two optional programs are started when they are on the `PATH`.** `filter_cli_output` and the proxy pass output of more than 500 characters to `rtk`. Tools that search source code run `tg` from the `tensor-grep` package. Make sure that the `PATH` of the server contains only trusted directories.
- **Limits are not quotas.** Size and count limits protect the process. They do not separate one caller from another.

## Recommendations for operators

- Run the server with a dedicated, unprivileged account. The container image runs as a non-root user.
- Restrict the data directory to that account and include it in your backups.
- Set `GOTCONTEXT_ALLOWED_DIRS` to the projects that clients need.
- Review the tool calls that your MCP client asks you to approve.
- Use the `core_stable` [tool profile](../reference/MCP_TOOL_COUNTS.md) if clients only need the document tools.
- Keep the health port on a private interface and terminate TLS in front of the MCP port.
- Follow the [release notes](../../CHANGELOG.md) and [security advisories](https://github.com/oimiragieo/token-saver-5000/security/advisories) for updates.

## Known vulnerabilities

### Path traversal in versions up to 0.6.0

| | |
| --- | --- |
| Weakness | [CWE-22](https://cwe.mitre.org/data/definitions/22.html), path traversal |
| Severity | High, CVSS 7.5 as assessed by the project |
| Affected | All versions up to and including 0.6.0 |
| Fixed | 0.6.1, 26 November 2025 |

`ingest_context` accepted a `file_path` without validation, and `refresh_document` later read that path. A client with access to the tools could read any file that was readable for the account of the server.

Since 0.6.1, paths are validated when a document is ingested, and the file sync and version components check them again. [`test_path_validator.py`](../../tests/test_path_validator.py) and [`test_export_path_confinement.py`](../../tests/test_export_path_confinement.py) cover traversal sequences, symbolic links and absolute paths.

If you ran an affected version with untrusted clients, assume that files readable for that account may have been disclosed, and replace the credentials stored in them.

## Reporting a vulnerability

Do not report security vulnerabilities in public GitHub issues.

[Submit a private report through GitHub Security Advisories](https://github.com/oimiragieo/token-saver-5000/security/advisories/new).

Include:

1. a description of the vulnerability
2. the steps to reproduce it, with the version and the transport you used
3. a proof of concept, if you have one
4. your assessment of the impact
5. a suggested fix, if you have one

### Response times

| Step | Target |
| --- | --- |
| First response | Within 48 hours |
| Severity assessment | Within 5 business days |
| Fix, critical severity | Within 7 days |
| Fix, high severity | Within 14 days |
| Fix, medium severity | Within 30 days |
| Fix, low severity | Next minor release |
