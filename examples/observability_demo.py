#!/usr/bin/env python3
"""
OpenTelemetry tracing and structured logging.

The example traces the ingestion and search of two documents and shows:

1. nested spans with attributes taken from the compression result
2. events and recorded exceptions
3. log records that carry the trace and span identifiers
4. span context in concurrent asyncio tasks

Requires the OpenTelemetry packages listed in ``requirements.txt``. Without them tracing is
disabled and the example still runs. Run from the repository root:

    python examples/observability_demo.py

Spans are exported in batches and written to standard output as JSON; log records go to standard
error. Set ``OTEL_EXPORTER_OTLP_ENDPOINT`` to send the spans to an OTLP collector as well.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.observability import configure_observability, get_observability
from src.semantic_compressor import SemanticCompressor
from src.structured_logging import configure_structlog, get_logger

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "benchmarks" / "corpus"
DOCUMENTS = ("small", "medium")


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}", flush=True)


def ingest_documents(compressor: SemanticCompressor) -> None:
    """Create one parent span for the batch and one child span for each document."""
    observe = get_observability()
    logger = get_logger()
    with observe.trace("batch_ingest", batch_size=len(DOCUMENTS)):
        for name in DOCUMENTS:
            with observe.trace("ingest", doc_id=name):
                text = (CORPUS / f"{name}.txt").read_text(encoding="utf-8")
                observe.add_event("document_loaded", {"characters": len(text)})
                result = compressor.ingest_file(text, name)
                observe.set_attributes(
                    {
                        "compression_ratio": result.compression_ratio,
                        "graph_nodes": result.total_nodes,
                    }
                )
                logger.info(
                    "Document ingested",
                    **observe.get_current_trace_context(),
                    doc_id=name,
                    graph_nodes=result.total_nodes,
                )


def record_failure(compressor: SemanticCompressor) -> None:
    """Record the exception on the span and let the caller handle it."""
    observe = get_observability()
    try:
        with observe.trace("ingest", doc_id="empty"):
            compressor.ingest_file("", "empty")
    except ValueError as error:
        print(f"Recorded and handled: {error}")


async def search_concurrently(compressor: SemanticCompressor) -> None:
    """Each task starts a child span of the span that was active when it was created."""
    observe = get_observability()

    async def search(name: str) -> None:
        with observe.trace("search", doc_id=name):
            node_ids = await asyncio.to_thread(
                compressor.search_semantic, "failure recovery", name, 3
            )
            observe.set_attribute("result_count", len(node_ids))
            print(f"{name}: {len(node_ids)} results, {observe.get_current_trace_context()}")

    with observe.trace("concurrent_search"):
        await asyncio.gather(*(search(name) for name in DOCUMENTS))


def main() -> int:
    configure_observability(
        service_name="token-saver-5000",
        environment="development",
        sampling_rate=1.0,
        enable_console_export=True,
    )
    configure_structlog(
        log_level="INFO",
        format="json",
        service="token-saver-5000",
        environment="development",
    )
    observe = get_observability()
    print(f"Tracing enabled: {observe.is_enabled()}")

    compressor = SemanticCompressor()

    print_section("1. Nested spans, events and correlated log records")
    ingest_documents(compressor)

    print_section("2. Recorded exception")
    record_failure(compressor)

    print_section("3. Concurrent tasks")
    asyncio.run(search_concurrently(compressor))

    print_section("4. Remaining spans")
    observe.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
