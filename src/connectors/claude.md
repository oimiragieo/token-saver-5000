# Folder guide: `src/connectors/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `base.py`

Base class and shared functions of the connectors.

| Kind | Name |
|------|------|
| `def` | `sanitize_segment` |
| `def` | `source_file_id` |
| `def` | `require_content` |
| `class` | `ConnectorDocument` |
| `class` | `BaseConnector` |

#### `github_connector.py`

Connector for files that were exported from a GitHub repository.

| Kind | Name |
|------|------|
| `class` | `GitHubConnector` |

#### `s3_connector.py`

Connector for objects that were exported from an S3 bucket.

| Kind | Name |
|------|------|
| `class` | `S3Connector` |

#### `slack_export_connector.py`

Connector for the channels of a Slack export.

| Kind | Name |
|------|------|
| `class` | `SlackExportConnector` |

#### `web_connector.py`

Connector for the text of web pages.

| Kind | Name |
|------|------|
| `class` | `WebConnector` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
