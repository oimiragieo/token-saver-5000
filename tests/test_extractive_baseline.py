from src.extractive_baseline import ExtractiveCompressor
from src.segment_compression_cache import SegmentCompressionCache


def test_extractive_compressor_prioritizes_query_relevant_sentences():
    text = (
        "Prompt caching reduces input cost when the stable prefix is reused exactly. "
        "Bananas are yellow and unrelated to this topic. "
        "Exact prefix matching is required for cache hits across repeated requests. "
        "Another irrelevant sentence talks about vacation weather."
    )

    result = ExtractiveCompressor().compress_text(
        text,
        query="How do cache hits work with stable prefixes?",
        target_tokens=18,
    )

    compressed = result["compressed_text"].lower()
    assert "stable prefix" in compressed
    assert "cache hits" in compressed or "cache hit" in compressed
    assert result["compressed_tokens"] < result["original_tokens"]
    assert result["selected_sentence_count"] >= 1


def test_text_of_stop_words_is_compressed():
    """The word weights need at least one word that is not a stop word."""
    result = ExtractiveCompressor().compress_text("It is. They were. And so on.", query="the")
    assert result["compressed_text"]


def test_cached_results_belong_to_one_token_limit():
    compressor = ExtractiveCompressor(cache=SegmentCompressionCache())
    text = " ".join(f"Sentence number {i} describes the storage layer." for i in range(40))
    small = compressor.compress_text(text, target_tokens=20)
    large = compressor.compress_text(text, target_tokens=200)
    assert small["compressed_tokens"] < large["compressed_tokens"]
