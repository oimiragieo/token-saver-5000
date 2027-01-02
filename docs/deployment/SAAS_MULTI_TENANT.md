# Multi-tenant deployment

This page is for teams that provide the server as shared infrastructure to several teams, customers or agents. It explains what the scope fields do, what they do not protect, and how to separate tenants.

Internal production use is free under the [license](../../LICENSE). Before you offer compression or retrieval to customers as a hosted or embedded service, read the [production use examples](../../COMMERCIAL.md).

## Isolation model

The server has one bearer token and no user accounts. Everyone who has the token can read, change and delete all documents on that server. The only supported isolation between tenants is a separate server for each tenant, each with its own:

- process or container
- data directory or volume
- token

Use one server for several people only when they may see each other's documents.

## Scope fields

Within one tenant, four optional fields organize documents, memories, prompt templates and reports:

| Field | Use |
| --- | --- |
| `workspace_id` | Project or workspace |
| `user_id` | Person who owns the data |
| `agent_id` | Assistant or automated worker |
| `session_id` | Conversation or job |

The fields prevent accidental mixing. They do not enforce access rights, because the caller chooses the values. [Scope fields](../guides/MCP_TOOLS_GUIDE.md#scope-fields) in the tool guide describes how tools compare them.

Some features have no scope or are shared by the whole process. Dialogue memory has one history for the whole server, and connector feeds are visible to every caller. Check the [data that is kept in memory](../guides/MCP_TOOLS_GUIDE.md#data-that-is-kept-in-memory) before you use these features for several people.

## Programs that call the tools directly

A Python program can pass its own context to `route_tool_call` instead of running the server. To serve several accounts in one process, the program must do two things for every call:

- Set `_registry_account` in the context to the authenticated account, or the context variable `registry_account` of `src.account_registry`. Every store that the process shares then has separate data for each account: memories, handoff bundles, evidence, multimodal documents, hidden tool outputs, templates, datasets, connector feeds, experiments, savings and journals.
- Supply a separate `compressor`, `persistence`, `version_manager`, `sync_manager`, `resource_manager` and `retrieval_history` for each account, because documents and their sizes are kept in these objects.

Each store keeps the data of up to 10,000 accounts in memory. When there are more, the data of the account that has not been used for the longest time is removed, and the log contains a warning. Distribute a larger number of accounts over several processes.

The server itself does not set an account.

## Request routing

Place a gateway in front of the servers. It performs these steps for every request:

1. Authenticate the caller.
2. Select the server of the tenant from the authenticated identity, never from a value in the request.
3. Replace the caller's token with the token of that server. Callers must not receive it.
4. Set the scope fields from the authenticated identity. Overwrite values that the caller has sent.
5. Apply rate limits and quotas for each caller. The [rate limits](DEPLOYMENT.md#rate-limits) of the server apply to the whole process.
6. Write an audit log with the identity, the tool and the scope.

The MCP request body contains the tool arguments in `params.arguments`. The gateway must parse the body to set the scope fields.

## Example

A company runs one server for each customer. Within a customer, `workspace_id` is the project, `user_id` is the signed-in person, and `agent_id` names the assistant. A report job uses its job number as `session_id`, so its documents can be listed by that field.

## Operational checklist

- Give each tenant a separate data directory, token, backup and encryption key for the disk.
- Store tokens in a secret manager, and replace a token when a person with access leaves.
- Keep port 8080 for health checks and metrics on a private network.
- Test regularly that a caller of one tenant cannot reach the server of another tenant.
- Set memory and processor limits for each server.
- Define how to delete a tenant: stop the server, then delete its data directory and backups.

## Related pages

- [Security policy](SECURITY.md)
- [MCP over HTTP](SECURITY.md#mcp-over-http)
- [Docker](DOCKER.md)
- [Kubernetes manifests](../../deployment/kubernetes/README.md)
- [Workflow orchestration](../guides/WORKFLOW_ORCHESTRATION.md)
