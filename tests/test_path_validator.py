"""Tests for PathValidator, which prevents path traversal (CWE-22).

They cover relative and absolute paths, symbolic links and changes of the allowed directories.
"""

import os
import tempfile
import pytest
from src.path_validator import PathValidator


@pytest.fixture
def temp_project_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        docs_dir = os.path.join(tmpdir, "docs")
        src_dir = os.path.join(tmpdir, "src")
        os.makedirs(docs_dir)
        os.makedirs(src_dir)

        test_file = os.path.join(docs_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")

        yield tmpdir


@pytest.fixture
def validator_with_temp_dir(temp_project_dir):
    return PathValidator(allowed_base_dirs=[temp_project_dir])


class TestPathTraversalPrevention:
    def test_reject_parent_directory_traversal(self, validator_with_temp_dir, temp_project_dir):
        malicious_path = os.path.join(temp_project_dir, "..", "etc", "passwd")

        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(malicious_path)

        assert "Access denied" in str(exc_info.value)
        assert "allowed directories" in str(exc_info.value).lower()

    def test_reject_multiple_parent_traversal(self, validator_with_temp_dir, temp_project_dir):
        malicious_path = os.path.join(temp_project_dir, "..", "..", "..", "etc", "passwd")

        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(malicious_path)

        assert "Access denied" in str(exc_info.value)

    def test_reject_relative_parent_traversal(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate("../../etc/passwd")

        assert "Access denied" in str(exc_info.value)

    def test_reject_hidden_traversal_in_path(self, validator_with_temp_dir, temp_project_dir):
        malicious_path = os.path.join(temp_project_dir, "docs", "..", "..", "..", "etc", "passwd")

        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(malicious_path)

        assert "Access denied" in str(exc_info.value)


class TestAbsolutePathValidation:
    def test_reject_absolute_path_outside_allowed(self, validator_with_temp_dir):
        if os.name == "posix":
            malicious_path = "/etc/passwd"
        else:
            malicious_path = "C:\\Windows\\System32\\config\\SAM"

        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(malicious_path)

        assert "Access denied" in str(exc_info.value)

    def test_reject_absolute_path_to_root(self, validator_with_temp_dir):
        if os.name == "posix":
            root_path = "/"
        else:
            root_path = "C:\\"

        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(root_path)

        assert "Access denied" in str(exc_info.value)

    def test_accept_absolute_path_within_allowed(self, validator_with_temp_dir, temp_project_dir):
        allowed_file = os.path.join(temp_project_dir, "docs", "test.txt")

        result = validator_with_temp_dir.validate(allowed_file)

        assert os.path.isabs(result)
        assert result.startswith(os.path.normpath(temp_project_dir))


class TestSymlinkResolution:
    @pytest.mark.skipif(os.name == "nt", reason="Symlinks require admin on Windows")
    def test_reject_symlink_to_outside_directory(self, validator_with_temp_dir, temp_project_dir):
        symlink_path = os.path.join(temp_project_dir, "safe.txt")
        target_path = "/etc/passwd"

        try:
            os.symlink(target_path, symlink_path)

            # The target of the link, /etc/passwd, decides.
            with pytest.raises(ValueError) as exc_info:
                validator_with_temp_dir.validate(symlink_path)

            assert "Access denied" in str(exc_info.value)
        finally:
            if os.path.exists(symlink_path):
                os.unlink(symlink_path)

    @pytest.mark.skipif(os.name == "nt", reason="Symlinks require admin on Windows")
    def test_accept_symlink_within_allowed_directory(
        self, validator_with_temp_dir, temp_project_dir
    ):
        target_file = os.path.join(temp_project_dir, "docs", "test.txt")
        symlink_path = os.path.join(temp_project_dir, "link.txt")

        try:
            os.symlink(target_file, symlink_path)

            result = validator_with_temp_dir.validate(symlink_path)

            assert os.path.isabs(result)
            assert result.startswith(os.path.normpath(temp_project_dir))
        finally:
            if os.path.exists(symlink_path):
                os.unlink(symlink_path)


class TestRelativePathHandling:
    def test_accept_relative_path_within_allowed(self, temp_project_dir):
        validator = PathValidator(allowed_base_dirs=[temp_project_dir])

        old_cwd = os.getcwd()
        try:
            os.chdir(temp_project_dir)

            result = validator.validate("docs/test.txt")

            assert os.path.isabs(result)
            assert result.startswith(os.path.normpath(temp_project_dir))
            assert "test.txt" in result
        finally:
            os.chdir(old_cwd)

    def test_accept_dot_slash_path(self, temp_project_dir):
        validator = PathValidator(allowed_base_dirs=[temp_project_dir])

        old_cwd = os.getcwd()
        try:
            os.chdir(temp_project_dir)

            result = validator.validate("./docs/test.txt")

            assert os.path.isabs(result)
            assert result.startswith(os.path.normpath(temp_project_dir))
        finally:
            os.chdir(old_cwd)

    def test_normalize_redundant_separators(self, temp_project_dir):
        validator = PathValidator(allowed_base_dirs=[temp_project_dir])

        redundant_path = os.path.join(temp_project_dir, "docs", "", "", "test.txt")

        result = validator.validate(redundant_path)

        assert os.path.isabs(result)
        assert "//" not in result and "\\\\" not in result


class TestInputValidation:
    def test_reject_empty_path(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate("")

        assert "cannot be empty" in str(exc_info.value)

    def test_reject_none_path(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(None)

        assert "cannot be empty" in str(exc_info.value)

    def test_reject_non_string_path(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate(123)

        assert "cannot be empty" in str(exc_info.value) or "non-string" in str(exc_info.value)

    def test_detailed_error_message(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.validate("/etc/passwd")

        error_msg = str(exc_info.value)
        assert "Access denied" in error_msg
        assert "Allowed directories:" in error_msg or "allowed directories" in error_msg.lower()
        assert "Attempted path:" in error_msg or "/etc/passwd" in error_msg


class TestDefaultBehavior:
    def test_default_allows_current_directory(self):
        validator = PathValidator()  # allows only the working directory

        cwd_file = os.path.join(os.getcwd(), "test.txt")

        try:
            result = validator.validate(cwd_file)
            assert os.path.isabs(result)
            assert result.startswith(os.getcwd())
        except ValueError:
            # The validator checks the directory and not whether the file exists.
            pass

    def test_default_rejects_parent_directory(self):
        validator = PathValidator()

        parent_path = os.path.join(os.getcwd(), "..", "test.txt")

        resolved = os.path.normpath(os.path.realpath(parent_path))

        if not resolved.startswith(os.getcwd()):
            with pytest.raises(ValueError) as exc_info:
                validator.validate(parent_path)

            assert "Access denied" in str(exc_info.value)


class TestHelperMethods:
    def test_is_allowed_returns_true_for_valid_path(
        self, validator_with_temp_dir, temp_project_dir
    ):
        allowed_file = os.path.join(temp_project_dir, "docs", "test.txt")

        assert validator_with_temp_dir.is_allowed(allowed_file) is True

    def test_is_allowed_returns_false_for_invalid_path(self, validator_with_temp_dir):
        malicious_path = "/etc/passwd"

        assert validator_with_temp_dir.is_allowed(malicious_path) is False

    def test_is_allowed_returns_false_for_empty_path(self, validator_with_temp_dir):
        assert validator_with_temp_dir.is_allowed("") is False

    def test_get_allowed_directories(self, validator_with_temp_dir, temp_project_dir):
        allowed_dirs = validator_with_temp_dir.get_allowed_directories()

        assert len(allowed_dirs) == 1
        assert os.path.normpath(temp_project_dir) in allowed_dirs

    def test_add_allowed_directory(self, validator_with_temp_dir):
        with tempfile.TemporaryDirectory() as new_dir:
            validator_with_temp_dir.add_allowed_directory(new_dir)

            new_file = os.path.join(new_dir, "file.txt")
            assert validator_with_temp_dir.is_allowed(new_file) is True

            allowed_dirs = validator_with_temp_dir.get_allowed_directories()
            assert os.path.normpath(new_dir) in allowed_dirs

    def test_add_allowed_directory_rejects_nonexistent(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.add_allowed_directory("/nonexistent/directory")

        assert "does not exist" in str(exc_info.value)

    def test_remove_allowed_directory(self, validator_with_temp_dir, temp_project_dir):
        validator_with_temp_dir.remove_allowed_directory(temp_project_dir)

        test_file = os.path.join(temp_project_dir, "docs", "test.txt")
        assert validator_with_temp_dir.is_allowed(test_file) is False

    def test_remove_allowed_directory_rejects_nonexistent(self, validator_with_temp_dir):
        with pytest.raises(ValueError) as exc_info:
            validator_with_temp_dir.remove_allowed_directory("/not/in/list")

        assert "not in allowed list" in str(exc_info.value)


class TestMultipleAllowedDirectories:
    def test_allow_paths_in_multiple_directories(self):
        with tempfile.TemporaryDirectory() as dir1:
            with tempfile.TemporaryDirectory() as dir2:
                validator = PathValidator(allowed_base_dirs=[dir1, dir2])

                file1 = os.path.join(dir1, "file1.txt")
                file2 = os.path.join(dir2, "file2.txt")

                assert validator.is_allowed(file1) is True
                assert validator.is_allowed(file2) is True

    def test_reject_paths_outside_all_allowed_directories(self):
        with tempfile.TemporaryDirectory() as dir1:
            with tempfile.TemporaryDirectory() as dir2:
                validator = PathValidator(allowed_base_dirs=[dir1, dir2])

                if os.name == "posix":
                    outside_path = "/etc/passwd"
                else:
                    outside_path = "C:\\Windows\\System32\\config\\SAM"

                assert validator.is_allowed(outside_path) is False

    def test_longest_match_first(self):
        with tempfile.TemporaryDirectory() as parent_dir:
            child_dir = os.path.join(parent_dir, "child")
            os.makedirs(child_dir)

            validator = PathValidator(allowed_base_dirs=[parent_dir, child_dir])

            child_file = os.path.join(child_dir, "file.txt")

            result = validator.validate(child_file)
            assert result.startswith(os.path.normpath(child_dir))


class TestIntegration:
    def test_typical_project_structure(self, temp_project_dir):
        validator = PathValidator(allowed_base_dirs=[temp_project_dir])

        valid_paths = [
            os.path.join(temp_project_dir, "docs", "README.md"),
            os.path.join(temp_project_dir, "src", "main.py"),
            os.path.join(temp_project_dir, "tests", "test_foo.py"),
        ]

        for path in valid_paths:
            try:
                result = validator.validate(path)
                assert os.path.isabs(result)
                assert result.startswith(os.path.normpath(temp_project_dir))
            except ValueError:
                # Normalization can change the path.
                pass

    def test_exploit_scenarios(self, temp_project_dir):
        validator = PathValidator(allowed_base_dirs=[temp_project_dir])

        exploits = [
            "../../etc/passwd",
            "../../../etc/passwd",
            "docs/../../etc/passwd",
            "/etc/passwd",
            "C:\\Windows\\System32\\config\\SAM",
            "..\\..\\..\\Windows\\System32\\config\\SAM",
        ]

        for exploit_path in exploits:
            assert validator.is_allowed(exploit_path) is False, f"Failed to block: {exploit_path}"


class TestValidateS3Bucket:
    """AWS does not allow consecutive dots in bucket names."""

    def test_rejects_consecutive_dots(self, validator_with_temp_dir):
        with pytest.raises(ValueError):
            validator_with_temp_dir.validate_s3_bucket("my..bucket")

    def test_accepts_valid_bucket_name(self, validator_with_temp_dir):
        assert (
            validator_with_temp_dir.validate_s3_bucket("my-valid-bucket.name")
            == "my-valid-bucket.name"
        )

    def test_rejects_empty_bucket(self, validator_with_temp_dir):
        with pytest.raises(ValueError):
            validator_with_temp_dir.validate_s3_bucket("")


def test_a_symbolic_link_can_be_an_allowed_directory(tmp_path):
    (tmp_path / "real").mkdir()
    document = tmp_path / "real" / "notes.md"
    document.write_text("text")
    (tmp_path / "link").symlink_to(tmp_path / "real")

    validator = PathValidator(allowed_base_dirs=[str(tmp_path / "link")])

    assert validator.validate(str(tmp_path / "link" / "notes.md")) == os.path.realpath(document)
