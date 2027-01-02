# Changelog

This file lists the changes that matter to people who install, operate or integrate Token Saver 5000.
The Git history contains the details. Versions before 1.0 can contain incompatible changes in a minor
version.

## [Unreleased]

### Changed

- **Results without repeated content.** `read_skeleton` returned the skeleton twice and a summary of
  each node in addition, so that a result could be as long as the document. It now returns
  `cache_stable_prefix` and `node_map` only if the arguments of the same name are true, and
  `query_skeleton` has no `node_map`. The savings report uses the size of the complete result.
- **Handoff bundles** contain the skeleton once. `create_handoff_bundle` returns the identifiers and
  the token estimate, `get_handoff_bundle` returns the content in one `format` (`json` or `toon`), and
  `replay_handoff_bundle` returns only the text to replay and the audit data.
- **`skeleton_tokens` and the compression ratio count the complete skeleton.** The header with the
  identifier and the totals, about 50 tokens, was left out, so the reported savings were too high,
  mainly for short documents. The size of the skeletons has not changed. In the two cases of the
  benchmark, the average ratio is now 3.07 and no longer 6.39.
- A new `file_id` with `.` or an empty name between slashes, such as `./guide.md`, is refused, and the
  message names the identifier to use. Before, such a document could replace another one after a
  restart. Stored documents with these identifiers stay available.
- **Proxy options** `--blocklist` and `--allowlist` replace `--blacklist` and `--whitelist`. The old
  names still work. A refused call now has the reason `blocked` or `not_allowed`. Adapt code that
  compares the previous values `blacklisted` and `not_whitelisted`.
- Tool descriptions, messages, command-line help and documentation use the same terms for the same
  things and state what a tool returns. Adapt code that compares the text of messages.
- The evidence and blind spot checks of the Claude skill use the similarity limit of the installed
  embedding model.
- Tool definitions contain the MCP annotations `readOnlyHint`, `destructiveHint`, `idempotentHint`
  and `openWorldHint`, so that a client can ask the user before a tool deletes data.
- The default models are downloaded from Hugging Face in a fixed version, so that results do not
  change when a repository is updated. Without network access, a cached model of another version is
  not used.
- The container image installs exact package versions and checks their hashes. A weekly workflow
  compares them with the list of known vulnerabilities.
- CI checks documentation, docstrings, comments and messages against the
  [writing standard](docs/getting-started/CONTRIBUTING.md#writing-standard), and the types of the
  source code with mypy.
- `prune_by_relevance`, `generate_rewrite_prompt` and `run_experiment` refuse ratios and thresholds outside
  the range from 0 to 1.
- The first `afm_build_context` of a long conversation with short messages is about three times faster,
  because the embeddings of the messages are calculated together.

### Security

- Programs that serve several accounts in one process now have separate memories, handoff bundles,
  evidence, multimodal documents and hidden tool outputs for each account. See
  [Programs that call the tools directly](docs/deployment/SAAS_MULTI_TENANT.md#programs-that-call-the-tools-directly).
  The analysis tools use the documents of the calling account.
- Every tool rejects the internal identifier of a document in another scope. Names of files,
  multimodal documents and connector feeds that start with `scope__` are refused.
- Prompt templates, datasets, experiment runs, playbooks, saved outputs, session settings, savings
  and journals are separate for each workspace, user and agent. Templates, datasets, experiment runs
  and playbooks are also separate for each session. Pass the same scope fields to create and to use
  them. Savings of calls with a workspace, user or agent start at zero after the update, because each
  scope has its own journal.
- `search_timeline` and `get_stats` without scope fields use only data without a scope.
  `manage_context` accepts all scope fields.
- Hidden files of the home directory stay refused if the server starts in a directory above it.
- Warnings of all modules and libraries and the requests to the MCP endpoint are written to the log as
  JSON and without known credential formats, as the documentation says.
  This includes the messages of `huggingface_hub` and `transformers`, which install their own log handler.
- An empty `HTTP_HOST` means `127.0.0.1` and no longer all addresses.
- The index files of a deleted document are removed from ChromaDB. They contained its embeddings and could
  contain parts of its text. ChromaDB also kept these files when a document was ingested again, so the
  data directory grew with every change. Files that earlier versions left are deleted when the server
  starts. The [security policy](docs/deployment/SECURITY.md#limits-of-these-controls) describes a
  remaining limit of ChromaDB.

### Fixed

- A message that ends in half of an emoji, or a number with more than 64 bits, no longer makes a
  conversation, the knowledge index or a budget unusable. The text is repaired, and the number is refused.
- Session IDs can be longer than a file name.
- Texts and files with a byte order mark are read correctly, also files in UTF-16, which PowerShell
  writes. `detect_dead_code` no longer reports a module as unused if the file that imports it starts with
  such a mark. Filter rules in such a file are used.
- `verify_code_flow_delta` includes the cases of `match` statements, and explains that an expression is
  too long instead of failing with an internal error.
- `PersistenceManager.clear_all` no longer fails with ChromaDB after a document was deleted.
- **ChromaDB storage** (extra `chromadb`): documents stored as JSON stay available after ChromaDB is
  installed and move to it when they are saved again. Documents with lists or dictionaries in their
  metadata, or with more than 5,461 passages, are saved. Headings and other passage data are kept
  after a restart. Deleting a document also removes its text from the unused pages of the database
  file. The server logs a warning if documents are in ChromaDB and it is not installed. The extra
  requires ChromaDB 1.0 or later.
- **Original text.** `modulate_region` with the level `RAW` returns an exact part of the document.
  Before, the indentation of a first line, line breaks between paragraphs and the spaces in JSON could
  change, and later parts of a long section repeated its heading. Paragraphs are also recognized in
  files with the line endings of Windows and of old Mac systems.
- The chunking strategy and the skeleton ratio are saved with a document and used again when it is
  updated. A failed update no longer changes the stored document, and `get_stats` reports the same
  numbers before and after a restart.
- **Source code in the Python API.** The chunks of `CodeSemanticCompressor` contain the complete file.
  Before, everything else in the first and last line of a function was lost, such as comments and the
  statements between the functions of minified JavaScript. The MCP tools do not use this class.
  - Typed functions of TypeScript, CommonJS modules and imports over several lines are recognized.
  - Code outside of functions, such as a JavaScript class, is split into blocks of up to 50 lines.
  - Incomplete JavaScript no longer takes time that grows with the square of its size.
- **Estimated savings.** The estimate of `ingest_context`, `discover_savings` and `should_compress`
  depends on the number of nodes of a text, and a text whose skeleton would be longer is recommended
  for direct reading. Before, `discover_savings` assumed savings of 80% to 92%, `should_compress`
  assumed ratios of up to 15, and `ingest_context` expected about 1.2 for most documents. With eleven
  files of this repository, the new estimate was within 10% of the actual size. `calculate_roi`
  assumes savings of 70% instead of 85%.
- **`filter_cli_output` and the output proxy** keep every line that reports a problem, also if it
  comes from a second command. Before, a build error after successful tests, a missed coverage limit,
  a dependency conflict, a merge conflict or an error between progress lines could be removed.
  - Failed tests are listed with their name, file and message, for pytest, Jest, Vitest, Cargo and Go.
  - `git status` shows conflicts and untracked files. Diffs are counted by their hunks, and the
    message of a commit is kept.
  - Lint output is grouped for every rule code and shows locations. Directory trees keep their levels.
  - Text with the word "added" or with many slashes is no longer treated as the output of an
    installation or as a tree.
  - `compression_pct` is the percentage of removed characters. It was calculated from lines, so the
    original of JSON in one line was not saved.
  - Very long lines are processed in well under a second.
- **`as_of`** returns the facts that were valid at that time, including facts that were replaced or
  removed later. The stable prefix of `read_skeleton` leaves out facts that are not valid.
- **`verify_code_flow_delta`** compares functions with the same name separately, also checks functions
  inside `if`, `try` and `with`, and no longer reports code after `contextlib.suppress` as unreachable.
- **`detect_dead_code`** resolves absolute imports, also in projects with a `src` directory. Before, it
  reported files that are in use.
- **`compress_codebase`** handles large files, uses `query` without tensor-grep as well, and reports the
  real number of files.
- **`lint_knowledge`** took minutes for many memories and stopped all other requests. It now needs
  seconds, runs next to them and finds long near-duplicates.
- `search_memory` and `compile_knowledge` compare words in every script, not only in Latin letters.
- **Playbooks** keep bullets that contradict each other, such as "always" and "never". `ace_grow_context`
  merges duplicates, as documented, and returns their number as `bullets_merged`.
- **Prompt templates** can contain JSON and other braces. The error for placeholders without a value
  names them. Formats that could create a text of any length are refused.
- `diagnose_cache_miss` compares the cached tokens with the stable prefix instead of the complete input.
  `list_prefix_collisions` no longer reports several renders of one template.
- `advise_context` states the real savings for documents that are too short for the provider cache.
- `check_budget` no longer projects less than the recorded usage.
- `toon_encode` keeps the fields next to `results`.
- `visualize_graph_html` writes one page that works without a network connection, and no other files.
- **Facts of a document** are replaced by every kind of update. After `diff_reingest`,
  `refresh_document`, a directory or batch ingestion and a feed synchronization, `get_context_block`
  still contained the facts of the previous version, or none.
- `ingest_directory` ingests files whose names contain spaces, brackets, letters with accents and
  other special characters. The result contains the `path` of each file and the `file_id` for it.
- `sync_connector_feed` continues after a document that cannot be ingested and reports its error.
  `create_connector_feed` rejects names that cannot be used for documents.
- The word filter of the output proxy keeps words such as "may", "should" and "perhaps". A sentence can
  have the opposite meaning without them.
- Code keeps its decorators after a form feed, and the outline of deeply nested code does not fail.
- `check_file_sync` reports a file that changed while it was ingested, and no longer reports a file
  with Windows line endings as changed.
- `afm_build_context` returns the selected messages in full. It showed only their first 150 characters.
  Short messages are no longer replaced by a summary that is longer than the message.
- `evict_stale` includes documents without a recorded access, for example after a restart.
- `get_original_output` and `manage_context` return a long original in parts, with the new argument
  `offset`. Before, only the first 2,000 characters of such an original could be read.
- `capture_cache_telemetry` and `diagnose_cache_miss` add cached tokens to the input tokens of Claude
  models, because the API reports them separately. The hit ratio could exceed 100%. A Gemini response
  without cached tokens is a cache miss and no longer an error.
- `get_savings_report` calculates all amounts with the prices of the model in `model`.
- `search_timeline` lists each read and search once, with all times in the same format.
- `search_semantic` no longer fails if a document is replaced during the search.
- `multilevel_encode` adds sections until `available_tokens` is reached. It compared the budget with
  fixed limits, so that a result could use less than a tenth of it.
- `get_multi_level_skeleton` and `generate_rewrite_prompt` keep the order of the text after a restart.
  `generate_rewrite_prompt` reports an unknown document instead of returning an empty prompt.
- `ingest_context` returns the number of the stored version, which was always 1. `get_version_history`
  returns the size of each version, and token counts also for updates with `diff_reingest`.
- The examples of `tool_help` can be used as they are. Eleven of them failed.
- `search_semantic` returns the best results of the caller's scope with every compressor, and messages
  about documents or hidden outputs refer only to that scope.
- Proportional truncation stays within `hard_limit`.
- `advise_cache_strategy` uses the prices and the minimum prefix of the model. It reported the old
  cache type for Gemini 3.5 and later. `get_provider_profile` accepts `claude-sonnet-4-6`.
- Recommendations that depend on cache prices use the same prices as the model profiles.
- `advise_context` recommends current models, the cheapest first, and `configure_for_client` knows the
  context window of every model with a profile.
- `detect_dead_code` resolves relative imports, `from package import module` and `import a, b`. Names
  of directories above the project no longer affect the result.
- `generate_structural_summary` lists every kind of parameter and relative imports. In other languages
  than Python, it also finds declarations such as `export default function`, arrow functions, methods in
  Go and everything that starts with `public`.
- `discover_savings` applies its exclusions to paths inside the directory and supports patterns.
- `verify_code_flow_delta` accepts `false` for functions that must not change.
- `scar_compress` returns the number of dimensions in `target_dim`.
- Log entries of `ace_execute_cycle` contain the length of the task and not its text.
- The client benchmark starts the MCP server for Claude Code and ignores other configured servers.
- `check_environment` reports the statistics of the embedding cache.
- Batch ingestion keeps files with the same name from different directories.
- Code compression within a token budget keeps decorators and does not repeat one-line functions.
- Source files with the extensions `.pyw`, `.mjs`, `.cjs`, `.mts` and `.cts` are recognized.
- Empty or invalid input to the compression estimate, the benchmark and the verification gives a
  result instead of an exception.
- Multimodal documents are limited to `MAX_MULTIMODAL_DOCUMENTS` (200) for each account, and a new
  version of a document releases the memory of the previous one.
- The shutdown of tracing waits for the remaining spans no longer than its `timeout`.
- Experiment runs have random identifiers instead of numbers.
- Messages about a missing document contain the name that the client used, and an invalid time is
  reported with the accepted formats.
- `check_budget` returns the recorded tokens of each tool in `tokens_by_tool`. The argument
  `tool_name` had no effect.
- An evidence store in the context is used also while it is empty.
- The circuit breaker counts consecutive failures, and training checkpoints can be loaded again.
- `compile_knowledge` writes one file for each category inside the output directory, whatever the
  name of the category is. The index no longer overwrites the article of a category `index`.
- `lint_knowledge` does not report two memories that both forbid something as a contradiction.
- User profiles list rejected things as "avoid ..." and not as preferences.
- `ace_reflect` explains which step of the trajectory is incomplete. Before, the message was only the
  name of the missing field.
- `optimize_for_model` recommends the level `RAW` for exact quotes, code reviews and the verification of
  facts. Before, it used a budget that was not in the call and recommended an extract.
- Recommendations of a fidelity level stay within the token budget. If no level fits, the lowest one
  is recommended and the reasoning says so.
- A saved dialogue without vectors no longer gets the vectors of the previous version.
- A value that JSON cannot represent no longer destroys the evidence file.
- `token-saver-install-mcp --agent` uses `--config-path` and refuses `--server-key`.
- The proxy counts a call through `invoke_tool` once.
- **Proxy for other MCP servers:**
  - It accepts arguments with more than 1,024 values, whole numbers such as `5.0`, and properties that
    `patternProperties` can allow.
  - The search finds tools without a description. After the upstream server has stopped, each call
    returns an error that says so.
  - A `--` after arguments of the upstream command is passed on to that command, and options such as
    `--blocklist` in front of it still apply.
  - The summary covers only the current session and counts tokens instead of estimating them from the
    number of characters. A result that would not need fewer tokens stays as it is.
- **`compress_meta_tokens`** reports token counts instead of word counts and returns a text unchanged if
  replacing its phrases would not save tokens. Long texts take about a fifth of the time.
- **Setup:** installing again keeps the `env` settings of the entry, uninstalling also works if the
  configuration file is a link, and `--print-config` shows the configuration for the other options.
- **`gotcontext-stats`:** `--model` applies to the cost of all operations, and an operation that made a
  text longer counts as a loss.
- **`search_code`** reports a failed or interrupted search as an error and returns `overflow` if there
  were too many matches.
- Shortened linter output lists each message of a rule with its locations.
- **Settings:** all variables in `.env.example` are comments, so that an unchanged copy keeps the
  defaults of the container image. An empty number means the default, and an error names the variable.
  `GOTCONTEXT_ALLOWED_DIRS=/` and `GOTCONTEXT_EXPORT_DIR=~/exports` work. A line break after
  `HTTP_METRICS_TOKEN` is ignored.
- **Stopping the server** with a signal works if the port for health checks is in use, and the last
  traces are exported.
- **`file_url`** tries the other addresses of a host if one does not accept a connection, IPv4 first. It
  reads the encoding that an HTML or XML page names itself.
- Scans of large directories and searches in code do not block other calls.
- **Other languages than English:** the keyword search, the tool search of the proxy, `compress_codebase`
  and the topics of user profiles find words in every script. Playbooks keep guidelines that could
  contradict each other in another language.
- Cost estimates know all models that have a provider profile, and other spellings such as
  `claude-opus-4.8`. `calculate_roi` returns `price_is_known`.
- Python code that is nested too deeply for the parser gives no server error.
- `compress_codebase`, `detect_dead_code` and the code search of the benchmark work in directories with brackets in
  their name. They leave out installed packages such as `node_modules`.
- The history of facts keeps the last 50,000 events and 20 versions of each passage
  (`MAX_TIMELINE_EVENTS`, `MAX_FACT_VERSIONS`), so the memory use of a server has a limit. Times outside
  the years 1 to 9999 are refused.
- The scripts of the skills return exit code 2 for an input file that cannot be read. Exit code 1 means
  that the evidence is not sufficient.
- GraphML exports of documents with control characters, such as terminal colors, can be opened.
- `check_file_sync` with `diff_on_reread` tracks what each account has read, and reports a deleted source
  file instead of failing.
- `modulate_region` warns about a changed source file only if the file is on the computer of the server,
  as `read_skeleton` does. The warnings name `refresh_document` only if the tool is enabled.
- Prometheus reads the metrics of the Kubernetes pod once and not twice.
- The scripts of the compression skill compare words in every script and keep JSON input as JSON.
- `refresh_document` keeps the connector of a document.
- `advise_context` returns the recommended models in the same form with and without documents.

## [0.12.0] - 2027-01-01

### Upgrading from 0.11.0

- **Back up the data directory first.** The [upgrade guide](docs/deployment/DEPLOYMENT.md#upgrading)
  covers backup, a trial run and rollback.
- **The license changed** from MIT to BUSL 1.1. Running the server for yourself or your company stays
  free. See [Licensing and distribution](#licensing-and-distribution).
- **The embedding model changed** to `BAAI/bge-small-en-v1.5`. The server recalculates the vectors of
  a stored document before the first search that needs them, so that search takes longer. A local
  installation downloads the model (about 130 MB) on first use. The container image contains it. To
  keep the previous model, set `DEFAULT_TEXT_MODEL=all-MiniLM-L6-v2`.
- **Run the installer again** if you used `token-saver-install-mcp` for a project or for VS Code. It
  now writes `.mcp.json` in the project root and `servers` entries for VS Code, which are the
  locations that these clients read.
- **Tools read fewer files.** They no longer read the data directory of the server or hidden entries
  of your home directory. Set `GOTCONTEXT_ALLOWED_DIRS` to limit them to chosen directories.
- **Skeletons** start with the line `Skeleton-Version: 2`, and the hint about `modulate_region`
  appears once in the header and not on every hidden node. Adapt code that parses skeletons.
- **Tool errors** set the error flag of MCP, so clients can treat them as failures.
- **The proxy** no longer shortens results by default. Set a lower `--refiner-ratio` to allow it.
- **The health and metrics server** listens on `127.0.0.1` by default. Set `HTTP_HOST=0.0.0.0` to
  listen on all interfaces, as the container image does.
- **Settings that had no effect are gone**: `DATA_DIR`, `MAX_DOCUMENT_SIZE_MB`,
  `HEALTH_CHECK_CACHE_SECONDS`, `MIG_MIN_CORPUS_TOKENS`, `F11_GATE_IDF_TAU` and
  `F11_GATE_SCORE_FLOOR`.
- **Similarity limits depend on the model.** The checks for sufficient evidence and for blind spots
  use 0.60 for the new embedding model and 0.35 for `all-MiniLM-L6-v2`. Pass `min_similarity` or
  `confidence_threshold` to choose your own limit.
- **Connector feeds need `content`** for each document. `multimodal_ingest` refuses `image_paths`,
  which it accepted and ignored before. Use `ingest_multimodal` for images.
- The `onnx` extra installs `optimum-onnx`, which replaces `optimum[exporters]`.

### Licensing and distribution

- The [published 0.11.0 wheel](https://pypi.org/project/gotcontext-server/0.11.0/) remains under MIT.
  For earlier source checkouts, consult the license included with that revision.
- The [production grant](LICENSE) covers internal use and applications that use the engine behind the
  scenes. [Examples](COMMERCIAL.md) explain when providing functionality to customers needs a separate
  agreement. Each new version with these terms converts to Apache 2.0 four years after its first public
  distribution under BUSL.
- Python packages and the container image include the license, the [attribution notices](NOTICE) and
  the commercial guide.

### Security

- File tools, `create_dataset`, `detect_dead_code`, `compress_codebase`, `search_code` and document
  refreshes accept only paths inside the readable directories.
- Graph exports write only new files with the matching extension inside the export directory, which
  `GOTCONTEXT_EXPORT_DIR` sets.
- Handoff bundles find a document only within the scope of the caller.
- Prompts, datasets, experiments, connectors and playbooks are stored separately for each scope. The
  arguments `workspace_id`, `user_id`, `agent_id` and `session_id` separate data. They are not access
  control.
- The lists of allowed and denied tools of the proxy apply to every tool.
- Downloads refuse private network addresses, and `gc_read_doc` contacts only the product website.
- Logs, session journals and saved originals remove known credential formats. Logs no longer contain
  message text.
- `HTTP_METRICS_TOKEN` protects `/metrics` with a bearer token.
- Large input without line breaks is processed in linear time.
- GitHub Actions are pinned to commits, and the download of kustomize is verified.

### Added

- **MCP over HTTP.** `MCP_TRANSPORT=http` serves MCP at `/mcp` on port 8000 for clients that cannot
  start the server themselves. Clients need the token in `MCP_HTTP_TOKEN`, and tools read no local
  files unless `MCP_HTTP_FILES_DIR` names a directory. See the
  [security documentation](docs/deployment/SECURITY.md#mcp-over-http).
- **Four tools**, 130 in total: `manage_context` replaces long tool outputs with short handles and
  restores the originals. `verify_code_flow_delta` finds branches, returns and calls that an edit
  removed. `gc_search_docs` and `gc_read_doc` search and read the documentation on gotcontext.ai.
- `ingest_context` can fetch a document from an HTTPS address (`file_url`) and can return a skeleton for
  a question in the same call (`query`).
- `check_file_sync` can return only what changed since the last read (`diff_on_reread`), and
  `compress_codebase` accepts a token budget (`budget_tokens`).
- `modulate_region` accepts a single `node_id`, and `advise_context` considers the model and the
  expected cache hit rate.
- The metrics `tool_calls_total` and `tool_call_duration_seconds` cover every tool.
- MCP resources can be read through the protocol.
- Optional and off by default: hybrid keyword and vector ranking (`GOTCONTEXT_SEARCH_RANKING`), reranking
  (`GOTCONTEXT_RERANK_ENABLED=1`) and structure-aware chunking (`GOTCONTEXT_STRUCTURED_CHUNKING=1`).
- The proxy passes environment variables to the upstream server (`--env`), starts it in another
  directory (`--upstream-cwd`) and ends calls after `--timeout` seconds.

### Changed

- **`GOTCONTEXT_DATA_DIR`** sets the directory for everything that the server stores. The default is
  still `.semantic_modulator_data` in the directory in which the server starts.
- **Collections have limits.** Memories, prompts, datasets, experiments, connector feeds, handoff
  bundles and saved originals remove their oldest entries first. The `MAX_*` and `TEE_*` settings in
  [`.env.example`](.env.example) set the limits.
- **`filter_cli_output` saves the original output** in the data directory when a command failed or the
  output became much shorter, and returns an `entry_id` for `get_original_output`. Known credential
  formats are removed first. `TEE_MODE=never` turns this off.
- **Compression profiles take effect.** `set_compression_profile` now sets the default ratio and level
  of detail for the session. Explicit arguments take precedence.
- **`adapt_to_context_window`** returns the same skeleton for the same input, and the skeleton fits the
  available tokens whenever the smallest level does.
- **`compile_knowledge` merges only identical memories.** It also merged memories that were merely
  similar, for example two different port numbers.
- **`EMBEDDING_TIER=onnx`** takes effect when PyTorch is installed. The value `tfidf` is refused with a
  warning, because its vectors cannot be stored.
- Model prices and context windows were compared with the price lists of the providers on 2027-01-01.
- **Savings are reported as measured.** Results that became longer count as losses, TOON is compared
  with compact JSON, and projections need data from at least 24 hours. `calculate_roi` refuses
  impossible values and compares with the current plan price of $49.
- **Rate limits apply to every call.** Concurrent calls wait for their turn, and the `RATE_LIMIT_*`
  settings take effect.
- **`toon_decode` returns the exact data** that `toon_encode` received, and `toon_encode` accepts lists.
- `check_environment` reports the memory of the process (`process_memory_mb`) in place of an estimate.
- Traces are exported only when an endpoint is set or `OTEL_ENABLE_OTLP` is `true`, and with TLS for
  `https` addresses.
- The server starts faster, because it loads scikit-learn, PyTorch and the embedding libraries only
  when they are needed.
- The container image is based on Wolfi and no longer contains PyTorch, scikit-learn or pip. It keeps
  its data in the volume `/data`. If you mounted a volume at `/app/.semantic_modulator_data`, mount it
  at `/data` instead.
- The Kubernetes manifests use MCP over HTTP, exactly one replica, a persistent volume and a token from
  a Secret that you create. The network policy admits only namespaces with a specific label. The alerts were
  replaced, because several used metrics that did not exist.
- The minimum version of `mcp` is 1.30.0, which limits the size of HTTP requests.
- Container images and PyPI releases are built only after the full CI workflow passes. CI installs the
  built wheel into a clean environment and runs the life cycle of a document against it.

### Fixed

- **Starting and stopping:** the server saves its state and exits when it receives `SIGTERM` or
  `Ctrl-C`. Logs go to standard error and no longer corrupt the messages on standard output.
- **Documents survive a restart**, including those from `batch_ingest_documents` and
  `ingest_directory`, and scoped documents and versions stored by 0.11.0. Replacements of documents,
  versions and metadata are atomic: a full disk or an interrupted process leaves the previous copy
  intact.
- **Ingesting keeps every word.** Similar sentences and passages were deleted, which could remove most
  of a document whose records differ only by a number. Similarity now only decides which nodes the
  skeleton shows. Repetitive documents therefore report more nodes and a lower ratio than before.
- **Ingesting a document again replaces all of it**, reuses unchanged vectors and keeps the link to its
  source file. The end of a longer previous version stayed searchable before.
- `ingest_context`, `modulate_region` and `delete_document` failed on a running server.
- Ingesting and searching work in the container image, and need no internet access.
- Scope filters apply before ranking, so other documents no longer displace results. Text that contains
  tokenizer markers can be ingested.
- Dialogue memory spends its token budget on the latest and the critical messages first. Ordinary
  words such as "topic", "server" and "every" no longer make a message critical.
- **Code files keep every line.** Statements outside functions, classes and imports, decorators, and
  one half of each getter and setter pair were missing from the ingested document.
- `clear_all` of the storage also deletes scoped documents and file metadata.
- Fetching a document reports the actual cause of a failure, such as an unknown host.
- Directories in `GOTCONTEXT_ALLOWED_DIRS` can be symbolic links.
- Invalid filter rules are reported in the log. They were ignored without a message.
- `add_memory` refuses invalid metadata before it stores the memory.
- File change detection works on systems that restrict MD5, such as systems in FIPS mode.
- Multimodal searches no longer return nodes of projects whose ID starts with the same text.
- `scripts/migrate_pickle.py` converts all storage files of versions before 0.8.0 to the current format.
- `ingest_directory` applies `**` patterns at any depth and does not enter excluded directories.
- Versions are found by their number after older ones were removed.
- The output of `pytest -v`, Docker, ESLint and installers is recognized more reliably.
- The proxy follows every page of the upstream tool list and keeps schemas and annotations.
- Project and user filter rules match custom commands. Budgets start again daily and monthly in UTC.
- `explain_compression_decision` explains the same selection that the skeleton shows.
- Free disk space is measured on the disk that holds the data, and a faulty cache check no longer makes
  the server report `degraded`.
- The server answers other requests while it splits a large document into chunks.
- The server reports its own version to MCP clients and not the version of the `mcp` library.
- `.env.example` states that the server does not load this file, and describes the effect of each
  setting correctly.

## [0.11.0] - 2026-04-23

### Added

- **Proxy for other MCP servers** (`token-saver-proxy`), which compresses their tool results and can
  replace long tool lists with three tools for discovery.
- **Knowledge tools:** `ingest_transcript`, `compile_knowledge`, `get_knowledge_index`, `lint_knowledge`
  and `search_memory_index` extract statements from conversations and compile them into linked articles.
- **Output and context tools:** `filter_cli_output`, `get_original_output`, `list_tee_entries`,
  `tee_store_stats`, `compress_meta_tokens`, `compress_codebase`, `search_code` and `recover_session`.
- **Budget and report tools:** `estimate_tokens`, `get_savings_report`, `get_savings_inline`,
  `discover_savings`, `calculate_roi`, `check_budget` and `export_team_data`, and the command
  `token-saver-stats`.
- **Model tools:** `configure_for_client`, `set_compression_profile`, `get_compression_profile`,
  `recommend_compression`, `advise_cache_strategy` and `assess_cache_compatibility`.
- Installer support for Claude Desktop, Claude Code, Cursor, Windsurf, Cline, VS Code, Codex and
  Gemini CLI, with a status report (`--doctor-all`).
- Custom filter rules in `.gotcontext.toml`.
- Tool profiles: `MCP_TOOL_PROFILE=core_stable` offers a smaller set of tools.
- The commands `gotcontext-mcp`, `gotcontext-setup`, `gotcontext-stats` and `gotcontext-proxy`. The
  `token-saver-*` commands remain.
- Support for Python 3.14.

### Changed

- Tool results are limited to 49,000 characters.
- Tool errors are JSON objects with the fields `error`, `message` and `tool`.
- Tool schemas have a stable order, so that providers can cache them.
- The health and metrics server starts with the MCP server when `HTTP_ENABLED=true`.

### Fixed

- `calculate_roi` accepts unknown models, and `export_team_data` skips invalid members.
- User identifiers are escaped in exported Prometheus metrics.
- Invalid regular expressions in filter rules are skipped.
- Importing the package no longer changes the logging configuration of the application.

## [0.10.0] - 2026-02-26

### Added

- Experimental tools: `toon_encode`, `toon_decode`, `scar_compress`, `scar_get_stats` and
  `multimodal_ingest`.
- `tool_help`, which documents each tool.
- A health and metrics server for Kubernetes probes and Prometheus (`HTTP_ENABLED`).
- A container image that runs without root, and manifests for Kubernetes.
- `.env.example`, which lists the settings.

### Changed

- ChromaDB is an optional extra. Without it, documents are stored as JSON files.
- Python 3.10 or later is required.

## [0.9.0] - 2025-11-29

### Added

- Compression of source code along its syntax tree, with a separate embedding model for code.
- `ingest_directory`, which ingests the files that match a pattern.

### Fixed

- Ingesting source code failed, and searches used the wrong model for code.
- Searching and deleting a document no longer affects documents whose identifier starts with the same
  text.

## [0.7.0] - 2025-11-27

### Added

- Rate limits for ingestion and compression.
- Structured logs, Prometheus metrics, OpenTelemetry traces and health checks.

## [0.6.0-beta] - 2025-11-26

### Added

- `batch_ingest_documents`, which ingests several documents concurrently.
- `export_graph_json`, `export_graph_graphml`, `visualize_graph_html` and
  `explain_compression_decision`.
- Embeddings with ONNX or TF-IDF as alternatives to PyTorch, and a cache for embeddings.

## [0.5.0-beta] - 2025-11-25

### Changed

- The server calculates embeddings in the background and answers other requests in the meantime.

## [0.4.4] - 2025-11-25

### Changed

- The server loads its state when it starts and saves it when it stops.

## [0.4.3] - 2025-11-25

### Security

- `sentence-transformers` 3.1.0 or later is required, which fixes CVE-2024-11392, CVE-2024-11393 and
  CVE-2024-11394.

## [0.4.0] - 2025-11-24

### Added

- Playbook tools that follow the Agentic Context Engineering paper.
- Detection of changed source files, and a version history with differences.

## [0.2.0] - 2025-11-22

### Added

- Persistent storage, limits for documents and storage, and an installer for MCP clients.
- Export and import of dialogue histories.

## [0.1.0]

- First release: semantic compression with five fidelity levels, retrieval of original passages, and
  support for text, source code and images.
