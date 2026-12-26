# Multi-Tenant SaaS Deployment

Use this guide when Token Saver 5000 is running as shared infrastructure for multiple teams, customers, or internal agents.

Internal production use is free under the [license](../../LICENSE). Before offering customers hosted or embedded compression or selective retrieval, check the [production use examples](../../COMMERCIAL.md).

## Scope Model

The [HTTP server](SECURITY.md#mcp-over-http) uses one shared bearer token. Anyone with that token can access all documents stored by that server. Use a separate server, data directory and token for each group that needs isolation.

Within a trusted group, use four scope fields to organize requests.

1. `workspace_id` identifies the workspace.
2. `user_id` identifies the user within that workspace.
3. `agent_id` identifies the automation or assistant.
4. `session_id` identifies a conversation or workflow run.

These fields appear across the MCP tool surface and should be forwarded consistently by any web tier, HTTP server, or job worker that fronts Token Saver 5000.

## Isolation Rules

1. Select the tenant’s server using the authenticated identity. Set `workspace_id` for the workspace within that server.
2. Use `user_id` to separate user-specific memories, prompt state, and personalization.
3. Use `agent_id` when multiple assistants share one workspace but should not leak state.
4. Use `session_id` for short-lived conversational state, imports, exports, and replayable workflows.

Resolve identity and permissions at the gateway. The caller can choose these fields, so a field value alone cannot establish identity or grant access.

## Recommended Request Routing

For HTTP or queue-based deployments:

1. Authenticate the caller at the API gateway or reverse proxy.
2. Resolve the caller to a `workspace_id`.
3. Attach `user_id` when the request is user-owned.
4. Attach `agent_id` for automated workers or role-based assistants.
5. Attach `session_id` when the operation belongs to a bounded conversation or job run.

This keeps downstream tools like memory, prompt registry, connector feeds, temporal exports, and handoff bundles aligned with the same isolation model.

## Suggested Service Patterns

### Single-tenant internal deployment

- One trusted team.
- `workspace_id` can be fixed or omitted intentionally.
- Good fit for stdio MCP plus local persistence.

### Multi-tenant web/API deployment

- Route callers through an authenticated gateway to the correct tenant’s server.
- Derive `workspace_id`, `user_id` and `agent_id` from the authenticated request.
- Put auth, rate limiting, and audit logging in front of the service.

### Agent platform deployment

- One workspace may have many agents.
- Use `agent_id` to isolate memory and prompt state per agent role.
- Use `session_id` to separate parallel runs and replay bundles.

## Operational Checklist

1. Validate scope fields at the edge before calling internal handlers.
2. Log resolved `workspace_id`, `user_id`, `agent_id`, and `session_id` in structured request metadata.
3. Keep customer-specific persistence paths and backups separated.
4. Test cross-workspace isolation regularly with launch-readiness suites.
5. Review the [workflow guide](../guides/WORKFLOW_ORCHESTRATION.md) so callers preserve the same scope across steps.

## Related Docs

- [Documentation index](../README.md)
- [Docker configuration](DOCKER.md)
- [Deployment and upgrades](DEPLOYMENT.md#upgrading)
- [MCP over HTTP](SECURITY.md#mcp-over-http)
