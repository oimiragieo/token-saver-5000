"""Unit tests for the ACE framework.

They cover the bullets and versions of a context, the generator, the reflector, the curator and
a complete cycle.
"""

import pytest
from unittest.mock import Mock

from src.ace_framework import (
    BulletType,
    ACEBullet,
    ACEContext,
    ACEGenerator,
    ACEReflector,
    ACECurator,
    ACEFramework,
    _is_same_guideline,
)
from src.embeddings import EmbeddingManager
from src.similarity import cosine_similarity


@pytest.fixture
def embedding_manager():
    return EmbeddingManager()


@pytest.fixture
def sample_bullet(embedding_manager):
    text = "Be concise and direct in responses"
    text_model = embedding_manager.get_text_embedder()
    embedding = text_model.encode(text, convert_to_numpy=True)
    return ACEBullet(
        text=text,
        bullet_type=BulletType.PRINCIPLE,
        embedding=embedding,
        confidence=0.6,
    )


@pytest.fixture
def sample_context(embedding_manager):
    """Return a context with four bullets of different types."""
    context = ACEContext()
    text_model = embedding_manager.get_text_embedder()

    bullets_data = [
        ("Be concise and direct", BulletType.PRINCIPLE, 0.7),
        ("Use examples when explaining", BulletType.STRATEGY, 0.6),
        ("Check for edge cases", BulletType.TACTIC, 0.5),
        ("No hallucinations allowed", BulletType.CONSTRAINT, 0.9),
    ]

    for text, bullet_type, confidence in bullets_data:
        embedding = text_model.encode(text, convert_to_numpy=True)
        bullet = ACEBullet(
            text=text,
            bullet_type=bullet_type,
            embedding=embedding,
            confidence=confidence,
        )
        context.add_bullet(bullet, delta_description=f"Added: {text}")

    return context


def test_bullet_creation(sample_bullet):
    assert sample_bullet.text == "Be concise and direct in responses"
    assert sample_bullet.bullet_type == BulletType.PRINCIPLE
    assert sample_bullet.confidence == 0.6
    assert sample_bullet.success_count == 0
    assert sample_bullet.failure_count == 0
    assert sample_bullet.source == "manual"
    assert len(sample_bullet.bullet_id) > 0
    assert sample_bullet.embedding.shape[0] > 0


def test_bullet_update_performance_success(sample_bullet):
    initial_confidence = sample_bullet.confidence
    sample_bullet.update_performance(success=True, confidence_boost=0.1)

    assert sample_bullet.success_count == 1
    assert sample_bullet.failure_count == 0
    assert sample_bullet.confidence == initial_confidence + 0.1
    assert sample_bullet.success_rate == 1.0


def test_bullet_update_performance_failure(sample_bullet):
    initial_confidence = sample_bullet.confidence
    sample_bullet.update_performance(success=False, confidence_boost=0.1)

    assert sample_bullet.success_count == 0
    assert sample_bullet.failure_count == 1
    assert sample_bullet.confidence == initial_confidence - 0.1
    assert sample_bullet.success_rate == 0.0


def test_bullet_success_rate_calculation(sample_bullet):
    assert sample_bullet.success_rate == 0.5

    sample_bullet.update_performance(success=True)
    sample_bullet.update_performance(success=True)
    sample_bullet.update_performance(success=False)

    assert sample_bullet.total_usage == 3
    assert sample_bullet.success_count == 2
    assert sample_bullet.failure_count == 1
    assert abs(sample_bullet.success_rate - 2 / 3) < 0.01


def test_bullet_confidence_bounds(sample_bullet):
    for _ in range(20):
        sample_bullet.update_performance(success=True, confidence_boost=0.1)
    assert sample_bullet.confidence <= 1.0

    for _ in range(40):
        sample_bullet.update_performance(success=False, confidence_boost=0.1)
    assert sample_bullet.confidence >= 0.0


def test_bullet_serialization(sample_bullet):
    bullet_dict = sample_bullet.to_dict()

    assert "bullet_id" in bullet_dict
    assert bullet_dict["text"] == sample_bullet.text
    assert bullet_dict["bullet_type"] == BulletType.PRINCIPLE.value
    assert bullet_dict["confidence"] == sample_bullet.confidence
    assert "success_rate" in bullet_dict
    assert "total_usage" in bullet_dict


def test_context_creation():
    context = ACEContext()

    assert len(context.bullets) == 0
    assert context.version == 1
    assert len(context.delta_history) == 0
    assert len(context.context_id) > 0


def test_context_add_bullet(embedding_manager):
    context = ACEContext()
    text = "Test bullet"
    text_model = embedding_manager.get_text_embedder()
    embedding = text_model.encode(text, convert_to_numpy=True)
    bullet = ACEBullet(text=text, bullet_type=BulletType.TACTIC, embedding=embedding)

    context.add_bullet(bullet, delta_description="Test add")

    assert len(context.bullets) == 1
    assert context.version == 2
    assert len(context.delta_history) == 1
    assert context.delta_history[0]["operation"] == "add"
    assert context.delta_history[0]["bullet_id"] == bullet.bullet_id


def test_context_update_bullet(sample_context):
    bullet_id = list(sample_context.bullets.keys())[0]
    old_bullet = sample_context.bullets[bullet_id]
    old_version = sample_context.version

    new_text = "Updated text"
    embedding_manager = EmbeddingManager()
    text_model = embedding_manager.get_text_embedder()
    embedding = text_model.encode(new_text, convert_to_numpy=True)
    updated_bullet = ACEBullet(
        text=new_text,
        bullet_type=old_bullet.bullet_type,
        embedding=embedding,
        confidence=0.8,
        bullet_id=bullet_id,
    )

    sample_context.update_bullet(bullet_id, updated_bullet, delta_description="Test update")

    assert sample_context.bullets[bullet_id].text == new_text
    assert sample_context.version == old_version + 1
    assert sample_context.delta_history[-1]["operation"] == "update"
    assert sample_context.delta_history[-1]["old_text"] == old_bullet.text


def test_context_remove_bullet(sample_context):
    bullet_id = list(sample_context.bullets.keys())[0]
    old_count = len(sample_context.bullets)
    old_version = sample_context.version

    sample_context.remove_bullet(bullet_id, delta_description="Test remove")

    assert len(sample_context.bullets) == old_count - 1
    assert bullet_id not in sample_context.bullets
    assert sample_context.version == old_version + 1
    assert sample_context.delta_history[-1]["operation"] == "remove"


def test_context_get_bullets_by_type(sample_context):
    principles = sample_context.get_bullets_by_type(BulletType.PRINCIPLE)
    constraints = sample_context.get_bullets_by_type(BulletType.CONSTRAINT)

    assert len(principles) == 1
    assert len(constraints) == 1
    assert principles[0].bullet_type == BulletType.PRINCIPLE
    assert constraints[0].bullet_type == BulletType.CONSTRAINT


def test_context_get_top_bullets(sample_context):
    top_bullets = sample_context.get_top_bullets(k=2, min_confidence=0.5)

    assert len(top_bullets) <= 2
    assert all(b.confidence >= 0.5 for b in top_bullets)
    if len(top_bullets) == 2:
        assert top_bullets[0].confidence >= top_bullets[1].confidence


def test_context_performance_stats(sample_context):
    stats = sample_context.get_performance_stats()

    assert stats["total_bullets"] == len(sample_context.bullets)
    assert "avg_confidence" in stats
    assert "avg_success_rate" in stats
    assert "by_type" in stats
    assert stats["by_type"][BulletType.PRINCIPLE.value] >= 0


def test_context_serialization(sample_context):
    context_dict = sample_context.to_dict()

    assert "context_id" in context_dict
    assert context_dict["version"] == sample_context.version
    assert "bullets" in context_dict
    assert len(context_dict["bullets"]) == len(sample_context.bullets)
    assert "delta_history" in context_dict
    assert "stats" in context_dict


def test_generator_creation(embedding_manager):
    generator = ACEGenerator(embedding_manager)
    assert generator.embedding_manager is not None


def test_generator_trajectory_generation(sample_context, embedding_manager):
    generator = ACEGenerator(embedding_manager)
    task = "Explain quantum computing to a beginner"

    trajectory = generator.generate_trajectory(
        task=task, context=sample_context, max_steps=3, top_k_bullets=2
    )

    assert len(trajectory) <= 3
    assert len(trajectory) > 0

    for step in trajectory:
        assert "step_number" in step
        assert "relevant_bullets" in step
        assert "reasoning" in step
        assert "confidence" in step
        assert 0.0 <= step["confidence"] <= 1.0


def test_generator_empty_context(embedding_manager):
    generator = ACEGenerator(embedding_manager)
    empty_context = ACEContext()
    task = "Test task"

    trajectory = generator.generate_trajectory(task=task, context=empty_context, max_steps=3)

    assert len(trajectory) == 0


def test_generator_finds_relevant_bullets(sample_context, embedding_manager):
    generator = ACEGenerator(embedding_manager)
    task = "Check for edge cases in the implementation"

    trajectory = generator.generate_trajectory(
        task=task, context=sample_context, max_steps=1, top_k_bullets=3
    )

    assert len(trajectory) > 0
    step = trajectory[0]
    bullet_texts = [b["text"] for b in step["relevant_bullets"]]
    assert len(bullet_texts) > 0


def test_reflector_creation(embedding_manager):
    reflector = ACEReflector(embedding_manager)
    assert reflector.embedding_manager is not None


def test_reflector_success_insights(embedding_manager):
    reflector = ACEReflector(embedding_manager)

    trajectory = [
        {"step_number": 1, "reasoning": "Step 1", "confidence": 0.8},
        {"step_number": 2, "reasoning": "Step 2", "confidence": 0.9},
    ]
    outcome = "Successfully completed the task"

    insights = reflector.reflect_on_trajectory(trajectory=trajectory, outcome=outcome, success=True)

    assert len(insights) > 0
    for insight in insights:
        assert "text" in insight
        assert "bullet_type" in insight
        assert "confidence" in insight
        assert insight["source"] == "reflection_success"
        assert insight["confidence"] >= 0.5


def test_reflector_failure_insights(embedding_manager):
    reflector = ACEReflector(embedding_manager)

    trajectory = [
        {"step_number": 1, "reasoning": "Step 1", "confidence": 0.3},
        {"step_number": 2, "reasoning": "Step 2", "confidence": 0.2},
    ]
    outcome = "Task failed due to incorrect approach"

    insights = reflector.reflect_on_trajectory(
        trajectory=trajectory, outcome=outcome, success=False
    )

    assert len(insights) > 0
    for insight in insights:
        assert "text" in insight
        assert insight["source"] == "reflection_failure"
        assert insight["confidence"] < 0.7


@pytest.mark.parametrize("step", [{}, {"confidence": "high"}, {"confidence": None}, "step"])
@pytest.mark.parametrize("success", [True, False])
def test_reflector_names_the_step_that_has_no_confidence(step, success):
    reflector = ACEReflector(embedding_manager=Mock())
    with pytest.raises(ValueError, match="Step 2 of the trajectory .* ace_generate"):
        reflector.reflect_on_trajectory([{"confidence": 0.9}, step], "Done", success)


def test_curator_creation(embedding_manager):
    curator = ACECurator(embedding_manager, deduplication_threshold=0.85)
    assert curator.embedding_manager is not None
    assert curator.deduplication_threshold == 0.85


def test_curator_integrate_new_insight(sample_context, embedding_manager):
    """An insight unlike the existing bullets is added as a new bullet."""
    before = {bullet.text for bullet in sample_context.bullets.values()}
    insight = {
        "text": "Migrate the billing database to PostgreSQL 16 before March",
        "bullet_type": BulletType.STRATEGY.value,
        "confidence": 0.7,
        "source": "reflection_success",
        "metadata": {},
    }

    ACECurator(embedding_manager).curate_insights(context=sample_context, insights=[insight])

    assert {bullet.text for bullet in sample_context.bullets.values()} == before | {insight["text"]}


def test_curator_skips_insight_missing_bullet_type(sample_context, embedding_manager):
    """The model can return an insight without the key ``bullet_type``. It is skipped."""
    curator = ACECurator(embedding_manager)
    initial_count = len(sample_context.bullets)

    malformed = {"text": "insight with no bullet_type", "confidence": 0.7, "source": "reflection"}
    curator.curate_insights(context=sample_context, insights=[malformed])

    assert len(sample_context.bullets) == initial_count


def test_curator_skips_insight_with_invalid_bullet_type(sample_context, embedding_manager):
    """An insight with an unknown ``bullet_type`` is skipped and does not raise ValueError."""
    curator = ACECurator(embedding_manager)
    initial_count = len(sample_context.bullets)

    bad = {
        "text": "valid text",
        "bullet_type": "not_a_real_type",
        "confidence": 0.7,
        "source": "reflection",
    }
    curator.curate_insights(context=sample_context, insights=[bad])

    assert len(sample_context.bullets) == initial_count


def test_curator_integrates_valid_insight_despite_malformed_sibling(
    sample_context, embedding_manager
):
    curator = ACECurator(embedding_manager)
    initial_count = len(sample_context.bullets)

    insights = [
        {"text": "missing bullet_type"},
        {
            "text": "Cache embeddings to cut repeated-encode latency",
            "bullet_type": BulletType.TACTIC.value,
            "confidence": 0.8,
            "source": "reflection",
        },
    ]
    curator.curate_insights(context=sample_context, insights=insights)

    assert len(sample_context.bullets) >= initial_count + 1


def test_curator_update_similar_insight(sample_context, embedding_manager):
    curator = ACECurator(embedding_manager, deduplication_threshold=0.90)

    similar_insight = {
        "text": "Be concise and direct in all responses",
        "bullet_type": BulletType.PRINCIPLE.value,
        "confidence": 0.8,
        "source": "reflection_success",
        "metadata": {},
    }

    initial_count = len(sample_context.bullets)
    curator.curate_insights(context=sample_context, insights=[similar_insight])

    assert len(sample_context.bullets) <= initial_count + 1


def test_curator_deduplication(embedding_manager):
    curator = ACECurator(embedding_manager, deduplication_threshold=0.80)
    context = ACEContext()
    text_model = embedding_manager.get_text_embedder()

    similar_bullets = [
        ("Be concise", BulletType.PRINCIPLE, 0.6),
        ("Be concise", BulletType.PRINCIPLE, 0.7),
    ]

    for text, bullet_type, confidence in similar_bullets:
        embedding = text_model.encode(text, convert_to_numpy=True)
        bullet = ACEBullet(
            text=text, bullet_type=bullet_type, embedding=embedding, confidence=confidence
        )
        context.add_bullet(bullet)

    initial_count = len(context.bullets)
    curator._deduplicate_bullets(context)

    assert len(context.bullets) < initial_count


def _insight(text: str) -> dict:
    return {"text": text, "bullet_type": "constraint", "confidence": 0.5}


@pytest.mark.parametrize(
    "first, second",
    [
        (
            "Always enable the cache for anonymous users.",
            "Never enable the cache for anonymous users.",
        ),
        ("Enable debug logging in production.", "Disable debug logging in production."),
        ("Use tabs for indentation.", "Avoid tabs for indentation."),
        ("Do store tokens in the log file.", "Don't store tokens in the log file."),
        ("You should squash the commits first.", "You should not squash the commits first."),
        ("You must log the request body.", "You must not log the request body."),
        ("Run linters before merging to main.", "Run linters after merging to main."),
        ("Keep the retry limit at 3 for the API.", "Keep the retry limit at 10 for the API."),
        ("Deploy on Tuesday, not on Friday.", "Deploy on Friday, not on Tuesday."),
    ],
)
def test_contradicting_bullets_are_no_duplicates(first, second, embedding_manager):
    curator = ACECurator(embedding_manager)
    embeddings = curator.text_model.encode([first, second], convert_to_numpy=True)
    assert cosine_similarity(embeddings[:1], embeddings[1:])[0, 0] > 0.85

    integrated = curator.curate_insights(ACEContext(), [_insight(first), _insight(second)])
    assert [bullet.text for bullet in integrated.bullets.values()] == [first, second]

    stored = ACEContext()
    for text, embedding in zip((first, second), embeddings, strict=True):
        stored.add_bullet(ACEBullet(text, BulletType.CONSTRAINT, embedding))
    curator.curate_insights(stored, [])
    assert [bullet.text for bullet in stored.bullets.values()] == [first, second]


def test_an_insight_replaces_its_duplicate_and_not_the_opposite_bullet(embedding_manager):
    curator = ACECurator(embedding_manager)
    context = curator.curate_insights(
        ACEContext(),
        [
            _insight("Never run the unit tests before each commit."),
            _insight("Run the unit tests before each commit."),
            _insight("Run the unit tests before every commit."),
        ],
    )
    assert [bullet.text for bullet in context.bullets.values()] == [
        "Never run the unit tests before each commit.",
        "Run the unit tests before every commit.",
    ]


def test_outcomes_with_different_numbers_are_merged(embedding_manager):
    """Otherwise reports about results would push the guidelines out of the playbook."""
    text = "High-confidence bullets (5 steps) led to success: Done, {} tests pass"
    insights = [{"text": text.format(count), "bullet_type": "learned"} for count in (12, 14)]
    context = ACECurator(embedding_manager).curate_insights(ACEContext(), insights)
    assert [bullet.text for bullet in context.bullets.values()] == [text.format(14)]


def test_curator_pruning(sample_context, embedding_manager):
    curator = ACECurator(embedding_manager)
    text_model = embedding_manager.get_text_embedder()

    for i in range(10):
        embedding = text_model.encode(f"Low confidence bullet {i}", convert_to_numpy=True)
        bullet = ACEBullet(
            text=f"Low confidence bullet {i}",
            bullet_type=BulletType.LEARNED,
            embedding=embedding,
            confidence=0.2,
        )
        sample_context.add_bullet(bullet)

    target_count = 5

    curator._prune_low_confidence_bullets(sample_context, target_count=target_count)

    assert len(sample_context.bullets) == target_count
    remaining_confidences = [b.confidence for b in sample_context.bullets.values()]
    assert all(c >= 0.2 for c in remaining_confidences)


def test_curator_max_bullets_limit(sample_context, embedding_manager):
    curator = ACECurator(embedding_manager)

    insights = []
    for i in range(20):
        insights.append(
            {
                "text": f"Unique insight number {i}",
                "bullet_type": BulletType.LEARNED.value,
                "confidence": 0.5 + (i * 0.01),
                "source": "reflection_success",
                "metadata": {},
            }
        )

    curator.curate_insights(context=sample_context, insights=insights, max_bullets=10)

    assert len(sample_context.bullets) <= 10


def test_framework_creation(embedding_manager):
    framework = ACEFramework(
        embedding_manager=embedding_manager,
        deduplication_threshold=0.85,
        max_bullets=100,
    )

    assert framework.generator is not None
    assert framework.reflector is not None
    assert framework.curator is not None
    assert framework.max_bullets == 100


def test_framework_create_initial_context(embedding_manager):
    framework = ACEFramework(embedding_manager)

    seed_bullets = [
        ("Be concise", BulletType.PRINCIPLE),
        ("Use examples", BulletType.STRATEGY),
        ("Check edge cases", BulletType.TACTIC),
    ]

    context = framework.create_initial_context(initial_bullets=seed_bullets)

    assert len(context.bullets) == 3
    assert context.version > 1  # Each added bullet increments the version.


def test_framework_execute_ace_cycle_success(sample_context, embedding_manager):
    framework = ACEFramework(embedding_manager, max_bullets=20)

    task = "Explain quantum computing simply"
    outcome = "Successfully explained with clear examples"
    initial_version = sample_context.version
    initial_bullet_count = len(sample_context.bullets)

    updated_context, trajectory = framework.execute_ace_cycle(
        task=task,
        context=sample_context,
        outcome=outcome,
        success=True,
        max_trajectory_steps=3,
    )

    assert len(trajectory) > 0
    assert all("step_number" in step for step in trajectory)

    # The version stays the same when the reflector returns no insight that is kept.
    assert updated_context.version >= initial_version
    assert (
        len(updated_context.bullets) >= initial_bullet_count - 2
    )  # Similar bullets can be merged.


def test_ace_cycle_does_not_write_the_task_to_the_log(sample_context, embedding_manager, caplog):
    framework = ACEFramework(embedding_manager, max_bullets=20)
    with caplog.at_level("DEBUG"):
        framework.execute_ace_cycle(
            task="private request", context=sample_context, outcome="private result", success=True
        )
    assert caplog.records
    assert "private" not in caplog.text


def test_framework_execute_ace_cycle_failure(sample_context, embedding_manager):
    framework = ACEFramework(embedding_manager, max_bullets=20)

    task = "Solve unsolvable problem"
    outcome = "Failed due to impossible constraints"
    initial_version = sample_context.version

    updated_context, trajectory = framework.execute_ace_cycle(
        task=task,
        context=sample_context,
        outcome=outcome,
        success=False,
        max_trajectory_steps=3,
    )

    assert len(trajectory) > 0

    # The version stays the same when the reflector returns no insight that is kept.
    assert updated_context.version >= initial_version


def test_framework_iterative_improvement(embedding_manager):
    framework = ACEFramework(embedding_manager, max_bullets=50)

    context = framework.create_initial_context(
        initial_bullets=[("Be helpful", BulletType.PRINCIPLE)]
    )

    tasks_and_outcomes = [
        ("Task 1", "Success", True),
        ("Task 2", "Success", True),
        ("Task 3", "Failure", False),
        ("Task 4", "Success", True),
    ]

    initial_version = context.version

    for task, outcome, success in tasks_and_outcomes:
        context, _ = framework.execute_ace_cycle(
            task=task, context=context, outcome=outcome, success=success
        )

    assert context.version >= initial_version

    assert len(context.bullets) >= 1


def test_full_ace_workflow(embedding_manager):
    framework = ACEFramework(embedding_manager, max_bullets=30)

    context = framework.create_initial_context(
        initial_bullets=[
            ("Be clear and concise", BulletType.PRINCIPLE),
            ("Provide examples", BulletType.STRATEGY),
        ]
    )

    assert len(context.bullets) == 2
    initial_version = context.version

    cycles = [
        ("Explain machine learning", "Explained with examples", True),
        ("Debug complex code", "Found the bug successfully", True),
        ("Predict stock prices", "Failed - too uncertain", False),
        ("Review code quality", "Identified improvements", True),
    ]

    for task, outcome, success in cycles:
        context, trajectory = framework.execute_ace_cycle(
            task=task, context=context, outcome=outcome, success=success
        )

        assert len(trajectory) > 0

    assert context.version >= initial_version
    assert len(context.bullets) >= 1

    stats = context.get_performance_stats()
    assert stats["total_bullets"] > 0
    assert "avg_confidence" in stats


def test_deduplication_prevents_bloat(embedding_manager):
    framework = ACEFramework(embedding_manager, max_bullets=20, deduplication_threshold=0.80)

    context = framework.create_initial_context(
        initial_bullets=[("Be concise", BulletType.PRINCIPLE)]
    )

    similar_tasks = [
        f"Explain {topic} concisely"
        for topic in ["topic A", "topic B", "topic C", "topic D", "topic E"]
    ]

    for task in similar_tasks:
        context, _ = framework.execute_ace_cycle(
            task=task, context=context, outcome="Success", success=True
        )

    assert len(context.bullets) < 20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize(
    "first, second",
    [
        ("Verwende den Cache.", "Verwende den Cache nicht."),
        ("Используйте кэш для запросов.", "Отключите кэш для запросов."),
        ("始终使用缓存", "始终不使用缓存"),
    ],
)
def test_guidelines_in_other_languages_are_not_merged_if_they_can_contradict(first, second):
    bullets = [ACEBullet(text, BulletType.CONSTRAINT, None) for text in (first, second)]
    assert not _is_same_guideline(*bullets)
