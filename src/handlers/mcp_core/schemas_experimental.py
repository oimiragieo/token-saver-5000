"""Schemas of the experimental tools, which are not intended for production."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

EXPERIMENTAL_TOOLS: list = [
    Tool(
        name="toon_encode",
        description=(
            "[EXPERIMENTAL] Write an object or a list of objects as a table with one line for "
            "each object. This saves tokens when the objects have the same fields. "
            "The result reports the savings compared with compact JSON."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "data": {
                    "type": ["object", "array"],
                    "items": {"type": "object"},
                    "description": "An object or a list of objects",
                },
            },
            "required": ["data"],
        },
    ),
    Tool(
        name="toon_decode",
        description=(
            "[EXPERIMENTAL] Return the objects in a table that toon_encode wrote. "
            "Tables of other TOON tools can use rules that this tool does not support."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "toon_input": {
                    "type": "string",
                    "description": "The toon_output of toon_encode",
                },
            },
            "required": ["toon_input"],
        },
    ),
    Tool(
        name="scar_compress",
        description=(
            "[EXPERIMENTAL] Reduce the dimension of the embeddings of a document with SCAR. "
            "Requires PyTorch. The model is not trained, so the results have no meaning."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "target_dim": {
                    "type": "integer",
                    "description": "Dimension of the result (default: 128)",
                    "default": 128,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id"],
        },
    ),
    Tool(
        name="scar_get_stats",
        description=(
            "[EXPERIMENTAL] Return whether PyTorch is installed and the state of the SCAR model."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="multimodal_ingest",
        description=(
            "[EXPERIMENTAL] Ingest text, code and images into one document. Images require Pillow. "
            "Use ingest_multimodal in production."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "text_content": {
                    "type": "string",
                    "description": "Text",
                },
                "code_content": {
                    "type": "string",
                    "description": "Source code",
                },
                "code_language": {
                    "type": "string",
                    "description": "Programming language of the code (default: python)",
                    "default": "python",
                },
                "image_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Paths of images inside an allowed directory",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id"],
        },
    ),
    Tool(
        name="verify_compression",
        description=(
            "[EXPERIMENTAL] Check the input and output of a compression: valid input and fidelity "
            "level, compression ratio and skeleton. Returns the violations."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "document": {
                    "type": "string",
                    "description": "Original text",
                },
                "skeleton_text": {
                    "type": "string",
                    "description": "Skeleton of the text",
                },
                "node_map": {
                    "type": "object",
                    "description": "Descriptions by node ID",
                },
                "original_tokens": {
                    "type": "integer",
                    "description": "Number of tokens in the original text",
                },
                "skeleton_tokens": {
                    "type": "integer",
                    "description": "Number of tokens in the skeleton",
                },
                "fidelity_level": {
                    "type": "string",
                    "description": "Fidelity level (ABSTRACT, OUTLINE, STRUCTURE, DETAILED, RAW)",
                },
            },
            "required": [
                "document",
                "skeleton_text",
                "original_tokens",
                "skeleton_tokens",
                "fidelity_level",
            ],
        },
    ),
    Tool(
        name="calculate_reward",
        description=(
            "[EXPERIMENTAL] Calculate a quality score for a compression. The five components are "
            "valid input and output, preserved meaning, compression ratio, graph consistency and "
            "memory use."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "input_text": {
                    "type": "string",
                    "description": "Original text",
                },
                "output_text": {
                    "type": "string",
                    "description": "Compressed text",
                },
                "input_tokens": {
                    "type": "integer",
                    "description": "Number of tokens in the original text",
                },
                "output_tokens": {
                    "type": "integer",
                    "description": "Number of tokens in the compressed text",
                },
                "fidelity_level": {
                    "type": "string",
                    "description": "Fidelity level (ABSTRACT, OUTLINE, STRUCTURE, DETAILED, RAW)",
                },
                "ssim_score": {
                    "type": "number",
                    "description": "SSIM score, if you have calculated one",
                },
            },
            "required": [
                "input_text",
                "output_text",
                "input_tokens",
                "output_tokens",
                "fidelity_level",
            ],
        },
    ),
    Tool(
        name="get_evidence_stats",
        description=(
            "[EXPERIMENTAL] Return statistics about the evidence store and check that its records "
            "are unchanged. Each record contains the hash of the previous one."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="generate_synthetic_tests",
        description=(
            "[EXPERIMENTAL] Generate test cases with unusual and extreme inputs for the "
            "compressor."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "test_type": {
                    "type": "string",
                    "description": "Type of test: boundary, dialogue, ace or all",
                    "default": "boundary",
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed for repeatable results",
                },
            },
        },
    ),
]
