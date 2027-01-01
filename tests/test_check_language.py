"""The writing standard is checked in every file under version control."""

import pytest

from scripts.check_language import check_file, tracked_files, ROOT


def test_repository_follows_the_writing_standard():
    findings = []
    for path in tracked_files():
        findings += check_file(path, (ROOT / path).read_text(encoding="utf-8"))
    assert not findings, "\n".join(map(str, findings))


@pytest.mark.parametrize(
    "text, rule",
    [
        ("# We cache the result.", "first person"),
        ("# The cache isn't shared.", "contraction"),
        ('"""Done with the import!"""', "exclamation mark"),
        ("# Simply call the function.", "informal word"),
        ("# A powerful cache.", "promotional word"),
        ("# Do NOT share the cache.", "capitals for emphasis"),
        ("# TODO: share the cache.", "work note"),
        ("# Normalise the path.", "British spelling"),
        ("# Tools on the blacklist are refused.", "non-inclusive term"),
        ("# Sanity check of the sizes.", "non-inclusive term"),
        ('raise ValueError("The cache can\'t be shared")', "contraction"),
    ],
)
def test_each_rule_reports_its_wording(text, rule):
    assert [finding.rule for finding in check_file("src/example.py", text + "\n")] == [rule]


@pytest.mark.parametrize(
    "path, text",
    [
        ("src/example.py", "# The server stores `NOT NULL` columns.\nsuper().__init__()\n"),
        ("src/example.py", 'QUERY = "CREATE TABLE t (id TEXT NOT NULL, size REAL NOT NULL)"\n'),
        ("tests/test_example.py", "MESSAGE = \"I'm allergic, so please don't forget!\"\n"),
        ("docs/example.md", "Run the command:\n\n```bash\necho 'just do it!'\n```\n"),
        ("deployment/example.yaml", "name: just-a-value\n"),
    ],
)
def test_code_and_sample_data_are_not_checked(path, text):
    assert check_file(path, text) == []


def test_comments_of_configuration_files_are_checked():
    finding = check_file("deployment/example.yaml", "replicas: 1  # Don't increase\n")[0]
    assert (finding.line, finding.rule) == (1, "contraction")
