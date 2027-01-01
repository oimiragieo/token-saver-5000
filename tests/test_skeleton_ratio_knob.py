"""The skeleton_ratio argument of ingest_context changes the result.

The value is stored per file_id, because all documents share one compressor. The tests call the
real handler with a real ``SemanticCompressor``.
"""

from __future__ import annotations

import pytest

from src.handlers.compression_handlers import handle_ingest

_TOPICS = (
    "Authentication",
    "Billing",
    "Resilience",
    "Caching",
    "Webhooks",
    "Migrations",
    "Telemetry",
    "RateLimiting",
    "Scheduling",
    "Search",
)


def _multi_section_doc(n_sections: int = 10) -> str:
    """A document whose sections use different words.

    Similar sections would be combined into one node.
    """
    sections = []
    for topic in _TOPICS[:n_sections]:
        body = " ".join(
            f"Sentence {k} about the {topic} subsystem behavior and design "
            f"rationale that is unique to {topic} number {k}."
            for k in range(20)
        )
        sections.append(f"## {topic}\n\n{body}")
    return "# Overview\n\n" + "\n\n".join(sections)


def _count_anchors(skeleton_text: str) -> int:
    return skeleton_text.count("[ANCHOR]")


class TestSkeletonRatioValidation:
    """Invalid values are rejected with a clear error."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_ratio", [0.0, -0.1, 1.5, "banana", True, False])
    async def test_invalid_skeleton_ratio_rejected(self, handler_context, bad_ratio):
        args = {
            "file_id": "bad_ratio_doc",
            "text": _multi_section_doc(3),
            "skeleton_ratio": bad_ratio,
        }
        with pytest.raises(ValueError, match="skeleton_ratio"):
            await handle_ingest(handler_context, args)

    @pytest.mark.asyncio
    async def test_auto_string_is_accepted(self, handler_context):
        args = {
            "file_id": "auto_ratio_doc",
            "text": _multi_section_doc(3),
            "skeleton_ratio": "auto",
        }
        # Must not raise.
        await handle_ingest(handler_context, args)

    @pytest.mark.asyncio
    async def test_valid_float_is_accepted(self, handler_context):
        args = {
            "file_id": "valid_ratio_doc",
            "text": _multi_section_doc(3),
            "skeleton_ratio": 0.5,
        }
        await handle_ingest(handler_context, args)


class TestSkeletonRatioTakesEffect:
    """A higher skeleton_ratio keeps more of the document."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("default, override", [("auto", None), (0.1, "auto"), ("auto", 0.1)])
    async def test_explanation_matches_rendered_nodes(self, handler_context, default, override):
        from src.handlers.visualization_handlers import handle_explain_compression_decision

        compressor = handler_context["compressor"]
        compressor.skeleton_ratio = default
        args = {"file_id": "decisions", "text": _multi_section_doc()}
        if override is not None:
            args["skeleton_ratio"] = override
        await handle_ingest(handler_context, args)

        skeleton = compressor._generate_skeleton("decisions")
        decisions = set()
        for node_id, label in skeleton.node_map.items():
            expected = "[KEPT]" if label.startswith("ANCHOR:") else "[DROPPED]"
            decisions.add(expected)
            explanation = await handle_explain_compression_decision(
                handler_context, {"file_id": "decisions", "node_id": node_id}
            )
            assert f"Status: {expected}" in explanation
        assert decisions == {"[KEPT]", "[DROPPED]"}

    @pytest.mark.asyncio
    async def test_higher_ratio_yields_more_anchors_than_lower_ratio(self, handler_context):
        doc = _multi_section_doc(10)

        await handle_ingest(
            handler_context, {"file_id": "ratio_low", "text": doc, "skeleton_ratio": 0.1}
        )
        await handle_ingest(
            handler_context, {"file_id": "ratio_high", "text": doc, "skeleton_ratio": 0.9}
        )

        compressor = handler_context["compressor"]
        low_skeleton = compressor._generate_skeleton("ratio_low")
        high_skeleton = compressor._generate_skeleton("ratio_high")

        low_anchors = _count_anchors(low_skeleton.skeleton_text)
        high_anchors = _count_anchors(high_skeleton.skeleton_text)

        assert low_anchors < high_anchors, (
            f"skeleton_ratio=0.1 gives {low_anchors} anchors, "
            f"skeleton_ratio=0.9 gives {high_anchors}"
        )
        # Same source document -> same total node count either way.
        assert low_skeleton.total_nodes == high_skeleton.total_nodes

    @pytest.mark.asyncio
    async def test_override_is_scoped_to_its_own_file_id(self, handler_context):
        """A ratio applies only to the document for which it was given."""
        doc = _multi_section_doc(10)

        await handle_ingest(
            handler_context, {"file_id": "scoped_a", "text": doc, "skeleton_ratio": 0.9}
        )
        await handle_ingest(handler_context, {"file_id": "scoped_b", "text": doc})

        compressor = handler_context["compressor"]
        assert compressor._file_skeleton_ratio_overrides.get("scoped_a") == 0.9
        assert "scoped_b" not in compressor._file_skeleton_ratio_overrides

    @pytest.mark.asyncio
    async def test_omitted_ratio_sets_no_override_and_uses_instance_default(self, handler_context):
        doc = _multi_section_doc(10)
        await handle_ingest(handler_context, {"file_id": "ratio_omitted", "text": doc})

        compressor = handler_context["compressor"]
        assert "ratio_omitted" not in compressor._file_skeleton_ratio_overrides

        skeleton = compressor._generate_skeleton("ratio_omitted")
        expected_floor = max(1, int(skeleton.total_nodes * compressor.skeleton_ratio))
        assert _count_anchors(skeleton.skeleton_text) == expected_floor
