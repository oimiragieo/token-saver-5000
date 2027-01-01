"""Handlers for the experimental tools.

Every response contains ``"experimental": true``. Optional dependencies are imported when a tool
needs them, so the server starts without them.
"""

from __future__ import annotations

import json
import logging
import inspect
from typing import TYPE_CHECKING, Any, Dict
from src.identity_scope import compose_scoped_file_id

if TYPE_CHECKING:
    from src.types import HandlerContext

logger = logging.getLogger(__name__)


def _scoped_doc_id(args: Dict[str, Any]) -> str:
    return compose_scoped_file_id(
        args["doc_id"],
        workspace_id=args.get("workspace_id"),
        user_id=args.get("user_id"),
        agent_id=args.get("agent_id"),
        session_id=args.get("session_id"),
    )


# --- Optional components ---


def _get_toon_serializer():
    """Return a TOONSerializer."""
    from src.toon_serializer import TOONSerializer

    return TOONSerializer()


def _get_multimodal_compressor(use_clip: bool = False, use_codebert: bool = False):
    """Return a MultiModalCompressor.

    Args:
        use_clip: Whether to embed images with CLIP
        use_codebert: Whether to embed code with CodeBERT
    """
    from src.multimodal_compressor import MultiModalCompressor

    return MultiModalCompressor(use_clip_for_images=use_clip, use_codebert_for_code=use_codebert)


def _get_scar_compressor(context: "HandlerContext"):
    """Return a SCAREnhancedCompressor with random weights, because no trained model is available.

    Raises:
        ImportError: If PyTorch is not installed
    """
    from src.scar_compressor import SCAREnhancedCompressor

    return SCAREnhancedCompressor(base_compressor=context["compressor"])


# --- TOON ---


async def handle_toon_encode(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Write an object or a list of objects as a compact table.

    The savings compare the table with JSON without spaces, because that is the shortest JSON
    form of the same data. ``savings_percent`` counts tokens, ``char_savings_percent`` characters.
    """
    data = args.get("data")
    if data is None:
        return json.dumps({"error": "Missing required argument: data", "experimental": True})

    if isinstance(data, dict):
        rows = data["results"] if isinstance(data.get("results"), list) else [data]
    else:
        rows = data

    try:
        toon_output = _get_toon_serializer().serialize_rows(rows)
    except ValueError as exc:
        return json.dumps({"error": f"TOON encoding failed: {exc}", "experimental": True})

    from src.token_estimation import TokenEstimator

    estimator = TokenEstimator()
    original_json = json.dumps(data, separators=(",", ":"))
    original_tokens = estimator.count_tokens(original_json)
    toon_tokens = estimator.count_tokens(toon_output)

    def _pct(before: int, after: int) -> float:
        return round(((before - after) / before * 100), 1) if before > 0 else 0.0

    return json.dumps(
        {
            "toon_output": toon_output,
            "original_chars": len(original_json),
            "toon_chars": len(toon_output),
            "original_tokens": original_tokens,
            "toon_tokens": toon_tokens,
            "savings_percent": _pct(original_tokens, toon_tokens),
            "char_savings_percent": _pct(len(original_json), len(toon_output)),
            "baseline": "compact JSON (json.dumps separators=(',',':'))",
            "experimental": True,
        }
    )


async def handle_toon_decode(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Return the objects in the output of toon_encode."""
    toon_input = args.get("toon_input")
    if not toon_input:
        return json.dumps({"error": "Missing required argument: toon_input", "experimental": True})

    try:
        rows = _get_toon_serializer().parse_rows(toon_input)
    except ValueError as exc:
        return json.dumps({"error": f"TOON decoding failed: {exc}", "experimental": True})
    return json.dumps({"data": rows, "experimental": True})


# --- SCAR ---


async def handle_scar_compress(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Reduce the dimension of a document's embeddings with SCAR.

    The model has random weights, so the result carries no meaning until the model is trained.

    Args:
        context: Handler context with the compressor
        args: Tool arguments with doc_id and optionally target_dim (default: 128)

    Returns:
        JSON with the original and the reduced dimension
    """
    doc_id = args.get("doc_id")
    if not doc_id:
        return json.dumps({"error": "Missing required argument: doc_id", "experimental": True})
    scoped_doc_id = _scoped_doc_id(args)

    try:
        try:
            import torch  # noqa: F401
        except ImportError:
            return json.dumps(
                {
                    "error": "SCAR requires PyTorch. Install with: pip install torch",
                    "experimental": True,
                }
            )

        compressor = context["compressor"]

        if scoped_doc_id not in compressor.graphs:
            return json.dumps(
                {
                    "error": f"Document '{doc_id}' not found. Ingest it first.",
                    "experimental": True,
                }
            )

        embeddings = []
        for chunk_id, chunk_data in compressor.chunks.items():
            # Text nodes are named {doc_id}_n0, code nodes {doc_id}::name.
            if not (
                chunk_id.startswith(f"{scoped_doc_id}_")
                or chunk_id.startswith(f"{scoped_doc_id}::")
            ):
                continue

            embedding = None
            if hasattr(chunk_data, "embedding"):
                embedding = chunk_data.embedding
            elif isinstance(chunk_data, dict) and "embedding" in chunk_data:
                embedding = chunk_data["embedding"]

            if embedding is not None:
                embeddings.append(embedding)

        if not embeddings:
            return json.dumps(
                {
                    "error": f"No embeddings found for document '{doc_id}'",
                    "experimental": True,
                }
            )

        import numpy as np

        embeddings_array = np.asarray(embeddings, dtype=np.float32)

        scar = _get_scar_compressor(context)
        target_dim = args.get("target_dim", 128)
        compress_signature = inspect.signature(scar.compress_embeddings)
        if "target_dim" in compress_signature.parameters:
            compressed = scar.compress_embeddings(embeddings_array, target_dim=target_dim)
        else:
            compressed = scar.compress_embeddings(embeddings_array)

        original_dim = embeddings_array.shape[-1]
        compressed_dim = compressed.shape[-1]

        return json.dumps(
            {
                "doc_id": doc_id,
                "original_dim": int(original_dim),
                "compressed_dim": int(compressed_dim),
                "reduction_ratio": round(original_dim / compressed_dim, 2),
                "num_vectors": len(embeddings),
                "model_trained": False,
                "experimental": True,
                "warning": "The model is not trained, so the results have no meaning.",
            }
        )

    except ImportError as e:
        return json.dumps({"error": f"SCAR dependency missing: {str(e)}", "experimental": True})
    except Exception as e:
        logger.error(f"SCAR compress failed: {e}")
        return json.dumps({"error": f"SCAR compression failed: {str(e)}", "experimental": True})


async def handle_scar_get_stats(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Return whether SCAR can run and the state of its model.

    Args:
        context: Handler context with the compressor
        args: Not used
    """
    try:
        pytorch_available = False
        pytorch_version = None
        try:
            import torch

            pytorch_available = True
            pytorch_version = torch.__version__
        except ImportError:
            pass

        stats = {
            "pytorch_available": pytorch_available,
            "pytorch_version": pytorch_version,
            "model_trained": False,
            "experimental": True,
        }

        if pytorch_available:
            try:
                _get_scar_compressor(context)
                stats["components"] = ["LearnableSemanticCompressor", "SemanticAlignmentModule"]
                stats["default_compression_dim"] = 128
                stats["warning"] = "The model has random weights. Train it before you use it."
            except Exception as e:
                stats["initialization_error"] = str(e)
        else:
            stats["install_hint"] = "pip install torch"

        return json.dumps(stats)

    except Exception as e:
        logger.error(f"SCAR stats failed: {e}")
        return json.dumps({"error": f"Failed to get SCAR stats: {str(e)}", "experimental": True})


# --- Multimodal content ---


async def handle_multimodal_ingest(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Ingest text, code and images into one document.

    Images require Pillow, and their paths must be inside an allowed directory.

    Args:
        context: Handler context with the path validator
        args: Tool arguments with doc_id and at least one of text_content, code_content and
            image_paths. code_language defaults to "python".

    Returns:
        JSON with the content types and the number of nodes
    """
    doc_id = args.get("doc_id")
    if not doc_id:
        return json.dumps({"error": "Missing required argument: doc_id", "experimental": True})
    scoped_doc_id = _scoped_doc_id(args)

    text_content = args.get("text_content")
    code_content = args.get("code_content")
    image_paths = args.get("image_paths", [])

    if not any([text_content, code_content, image_paths]):
        return json.dumps(
            {
                "error": "At least one content type required: text_content, code_content or image_paths",
                "experimental": True,
            }
        )

    try:
        validated_image_paths = []
        if image_paths:
            path_validator = context.get("path_validator")
            if path_validator is None:
                return json.dumps(
                    {
                        "error": "PathValidator not configured, so image paths cannot be checked",
                        "experimental": True,
                    }
                )

            for path in image_paths:
                try:
                    validated_path = path_validator.validate(path)
                    validated_image_paths.append(validated_path)
                except ValueError as e:
                    return json.dumps(
                        {
                            "error": f"Invalid image path '{path}': {str(e)}",
                            "experimental": True,
                        }
                    )

        if validated_image_paths:
            try:
                from PIL import Image  # noqa: F401
            except ImportError:
                return json.dumps(
                    {
                        "error": "Image support requires Pillow. Install with: pip install Pillow",
                        "experimental": True,
                    }
                )

        compressor = _get_multimodal_compressor(use_clip=False, use_codebert=False)

        content_items = []
        content_types = []

        if text_content:
            content_items.append({"type": "text", "content": text_content})
            content_types.append("text")

        if code_content:
            content_items.append(
                {
                    "type": "code",
                    "content": code_content,
                    "language": args.get("code_language", "python"),
                }
            )
            content_types.append("code")

        for img_path in validated_image_paths:
            content_items.append({"type": "image", "path": img_path})
            content_types.append("image")

        result = compressor.ingest_mixed_content(scoped_doc_id, content_items)

        return json.dumps(
            {
                "doc_id": doc_id,
                "content_types": content_types,
                "node_count": result.get("node_count", len(content_items)),
                "experimental": True,
                "note": "This tool is experimental and not intended for production.",
            }
        )

    except ImportError as e:
        return json.dumps(
            {"error": f"Multimodal dependency missing: {str(e)}", "experimental": True}
        )
    except Exception as e:
        logger.error(f"Multimodal ingest failed: {e}")
        return json.dumps({"error": f"Multimodal ingestion failed: {str(e)}", "experimental": True})


# --- Verification and test generation ---


def _get_compression_verifier():
    """Return a CompressionVerifier."""
    from src.compression_verifier import CompressionVerifier

    return CompressionVerifier()


def _get_reward_calculator():
    """Return a CompressionRewardCalculator."""
    from src.compression_rewards import CompressionRewardCalculator

    return CompressionRewardCalculator()


def _get_evidence_store():
    """Return the shared EvidenceStore."""
    from src.evidence_bundle import get_evidence_store

    return get_evidence_store()


def _get_experience_synthesizer(seed: int = None):
    """Return an ExperienceSynthesizer."""
    from src.experience_synthesis import ExperienceSynthesizer

    return ExperienceSynthesizer(seed=seed)


async def handle_verify_compression(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Check the input and the output of a compression against a set of contracts.

    Args:
        context: Not used
        args: Tool arguments with document, skeleton_text, original_tokens, skeleton_tokens,
            fidelity_level and optionally node_map

    Returns:
        JSON with the result and the violations
    """
    required = ["document", "skeleton_text", "original_tokens", "skeleton_tokens", "fidelity_level"]
    missing = [f for f in required if f not in args]
    if missing:
        return json.dumps({"error": f"Missing required arguments: {missing}", "experimental": True})

    try:
        verifier = _get_compression_verifier()

        original_tokens = args["original_tokens"]
        skeleton_tokens = args["skeleton_tokens"]
        compression_ratio = original_tokens / skeleton_tokens if skeleton_tokens > 0 else 0

        result = verifier.verify_compression_operation(
            document=args["document"],
            skeleton_text=args["skeleton_text"],
            node_map=args.get("node_map", {}),
            original_tokens=original_tokens,
            skeleton_tokens=skeleton_tokens,
            fidelity_level=args["fidelity_level"],
            compression_ratio=compression_ratio,
        )

        return json.dumps(
            {
                "verified": result.verified,
                "all_contracts_passed": result.all_contracts_passed,
                "preconditions_passed": (
                    result.preconditions.overall_passed if result.preconditions else True
                ),
                "postconditions_passed": (
                    result.postconditions.overall_passed if result.postconditions else True
                ),
                "violations": [v.to_dict() for v in result.violations],
                "experimental": True,
                "note": "Result of the contract checks for this compression.",
            }
        )

    except Exception as e:
        logger.error(f"Compression verification failed: {e}")
        return json.dumps({"error": f"Verification failed: {str(e)}", "experimental": True})


async def handle_calculate_reward(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Calculate the quality score of a compression from five components.

    Args:
        context: Not used
        args: Tool arguments with input_text, output_text, input_tokens, output_tokens,
            fidelity_level and optionally ssim_score

    Returns:
        JSON with the total score, the component scores and the weakest component
    """
    required = ["input_text", "output_text", "input_tokens", "output_tokens", "fidelity_level"]
    missing = [f for f in required if f not in args]
    if missing:
        return json.dumps({"error": f"Missing required arguments: {missing}", "experimental": True})

    try:
        calculator = _get_reward_calculator()

        reward = calculator.calculate(
            input_text=args["input_text"],
            output_text=args["output_text"],
            input_tokens=args["input_tokens"],
            output_tokens=args["output_tokens"],
            fidelity_level=args["fidelity_level"],
            ssim_score=args.get("ssim_score"),
        )

        weakest_name, weakest_score = reward.weakest_component

        return json.dumps(
            {
                "total_reward": round(reward.total_reward, 4),
                "passes_threshold": reward.passes_threshold(),
                "component_scores": {
                    k.value: round(v, 4) for k, v in reward.component_scores.items()
                },
                "weakest_component": weakest_name.value,
                "weakest_score": round(weakest_score, 4),
                "experimental": True,
                "note": "Quality score calculated from five components.",
            }
        )

    except Exception as e:
        logger.error(f"Reward calculation failed: {e}")
        return json.dumps({"error": f"Reward calculation failed: {str(e)}", "experimental": True})


async def handle_get_evidence_stats(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Return statistics of the evidence store and check its hash chain.

    Args:
        context: Not used
        args: Not used

    Returns:
        JSON with the number of bundles, the operations and the state of the chain
    """
    try:
        store = _get_evidence_store()

        stats = store.get_statistics()
        chain_valid, chain_errors = store.verify_chain()

        return json.dumps(
            {
                "total_bundles": stats.get("total_bundles", len(store)),
                "operations": stats.get("operations", {}),
                "chain_valid": chain_valid,
                "chain_errors": chain_errors[:5] if chain_errors else [],
                "experimental": True,
                "note": "Each bundle contains the hash of the previous one, which reveals changes.",
            }
        )

    except Exception as e:
        logger.error(f"Evidence stats failed: {e}")
        return json.dumps(
            {"error": f"Failed to get evidence stats: {str(e)}", "experimental": True}
        )


async def handle_generate_synthetic_tests(context: "HandlerContext", args: Dict[str, Any]) -> str:
    """Generate test cases for unusual and extreme inputs.

    Args:
        context: Not used
        args: Tool arguments with test_type ("boundary", "dialogue", "ace" or "all") and optionally
            seed

    Returns:
        JSON with the test cases
    """
    test_type = args.get("test_type", "boundary")
    seed = args.get("seed")

    try:
        synth = _get_experience_synthesizer(seed=seed)

        if test_type == "boundary":
            docs = synth.generate_boundary_cases()
            return json.dumps(
                {
                    "test_type": "boundary",
                    "count": len(docs),
                    "tests": [
                        {
                            "name": d.name,
                            "category": d.category.value,
                            "description": d.description,
                            "token_estimate": d.token_estimate,
                            "expected_behavior": d.expected_behavior,
                        }
                        for d in docs
                    ],
                    "experimental": True,
                    "note": "Documents at the limits of what the compressor accepts.",
                }
            )

        elif test_type == "dialogue":
            dialogues = synth.generate_dialogue_cases()
            return json.dumps(
                {
                    "test_type": "dialogue",
                    "count": len(dialogues),
                    "tests": [
                        {
                            "turns": len(d),
                            "preview": d[:2] if d else [],
                        }
                        for d in dialogues
                    ],
                    "experimental": True,
                    "note": "Conversations for testing the message memory.",
                }
            )

        elif test_type == "ace":
            cases = synth.generate_ace_cases()
            return json.dumps(
                {
                    "test_type": "ace",
                    "count": len(cases),
                    "tests": [
                        {
                            "name": c.get("name"),
                            "bullet_count": len(c.get("bullets", [])),
                            "expected": c.get("expected"),
                        }
                        for c in cases
                    ],
                    "experimental": True,
                    "note": "Edge cases for context engineering.",
                }
            )

        elif test_type == "all":
            suite = synth.generate_full_test_suite()
            return json.dumps(
                {
                    "test_type": "all",
                    "boundary_count": len(suite.documents),
                    "dialogue_count": len(suite.dialogues),
                    "ace_count": len(suite.ace_contexts),
                    "experimental": True,
                    "note": "Number of test cases of all types.",
                }
            )

        else:
            return json.dumps(
                {
                    "error": f"Unknown test_type: {test_type}. Use: boundary, dialogue, ace, or all",
                    "experimental": True,
                }
            )

    except Exception as e:
        logger.error(f"Synthetic test generation failed: {e}")
        return json.dumps({"error": f"Test generation failed: {str(e)}", "experimental": True})


# --- Registry ---

EXPERIMENTAL_HANDLERS = {
    "toon_encode": handle_toon_encode,
    "toon_decode": handle_toon_decode,
    "scar_compress": handle_scar_compress,
    "scar_get_stats": handle_scar_get_stats,
    "multimodal_ingest": handle_multimodal_ingest,
    "verify_compression": handle_verify_compression,
    "calculate_reward": handle_calculate_reward,
    "get_evidence_stats": handle_get_evidence_stats,
    "generate_synthetic_tests": handle_generate_synthetic_tests,
}
