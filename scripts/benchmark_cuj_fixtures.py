"""Deterministic CLI transcripts for the output filtering benchmark."""

GIT_DIFF_FIXTURE = "\n".join(
    [
        # 10 files, each with ~50 hunk lines
        f"diff --git a/src/module_{i:02d}.py b/src/module_{i:02d}.py"
        + "\nindex abc123..def456 100644"
        + f"\n--- a/src/module_{i:02d}.py"
        + f"\n+++ b/src/module_{i:02d}.py"
        + "\n@@ -10,6 +10,8 @@ class Service:"
        + "".join(
            f"\n-    old_line_{j} = None  # removed for refactoring pass {i}" for j in range(8)
        )
        + "".join(f"\n+    new_line_{j} = True  # added in refactoring pass {i}" for j in range(10))
        + "\n@@ -50,4 +52,4 @@ def process(data):"
        + f"\n-    return old_result_{i}"
        + f"\n+    return new_result_{i}"
        + "\n@@ -100,3 +102,5 @@ def validate(x):"
        + "\n-    if x is None:"
        + "\n-        raise ValueError('null')"
        + "\n+    if x is None or x == '':"
        + "\n+        raise ValueError('invalid value')"
        + "\n+    return True"
        for i in range(10)
    ]
)

PYTEST_FIXTURE = "\n".join(
    [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.12.0, pytest-7.4.0, pluggy-1.3.0",
        "rootdir: /app, configfile: pyproject.toml",
        "plugins: anyio-4.0.0, asyncio-0.21.0",
        "collected 48 items",
        "",
    ]
    + [f"tests/test_unit.py::test_happy_path_{i} PASSED" for i in range(20)]
    + [
        "tests/test_unit.py::test_auth_token_expiry FAILED",
        "tests/test_unit.py::test_cache_miss_on_ttl FAILED",
        "tests/test_unit.py::test_retry_after_503 FAILED",
    ]
    + [f"tests/test_integration.py::test_integration_{i} PASSED" for i in range(25)]
    + [
        "",
        "=================================== FAILURES ===================================",
        "__________________________ test_auth_token_expiry _____________________________",
        "",
        "    def test_auth_token_expiry():",
        "        token = create_token(expires_in=-1)",
        ">       assert is_valid(token)",
        "E       AssertionError: assert False",
        "E        +  where False = is_valid(Token(exp=1700000000))",
        "",
        "tests/test_unit.py:42: AssertionError",
        "__________________________ test_cache_miss_on_ttl ______________________________",
        "",
        "    def test_cache_miss_on_ttl():",
        "        cache.set('key', 'val', ttl=0)",
        ">       assert cache.get('key') is None",
        "E       AssertionError: assert 'val' is None",
        "",
        "tests/test_unit.py:87: AssertionError",
        "__________________________ test_retry_after_503 _______________________________",
        "",
        "    def test_retry_after_503():",
        "        with mock.patch('requests.get', side_effect=HTTPError(503)):",
        ">           client.fetch('/api/resource')",
        "E           MaxRetryError: gave up after 3 attempts",
        "",
        "tests/test_unit.py:134: AssertionError",
        "=========================== short test summary info ============================",
        "FAILED tests/test_unit.py::test_auth_token_expiry - AssertionError: assert False",
        "FAILED tests/test_unit.py::test_cache_miss_on_ttl - AssertionError: assert 'val' is None",
        "FAILED tests/test_unit.py::test_retry_after_503 - MaxRetryError: gave up after 3 attempts",
        "================== 3 failed, 45 passed in 12.34s ====================",
    ]
)

NPM_INSTALL_FIXTURE = "\n".join(
    [
        "npm warn deprecated lodash@4.17.20: Critical security issue in prototype pollution",
        "npm warn deprecated request@2.88.2: request has been deprecated",
        "npm warn deprecated har-validator@5.1.5: this library is no longer supported",
        "",
    ]
    + [f"npm timing reifyNode:node_modules/pkg-{i} Completed in {50 + i * 3}ms" for i in range(15)]
    + [
        "npm timing idealTree Completed in 843ms",
        "npm timing reify Completed in 6732ms",
        "",
        "added 312 packages, and audited 313 packages in 7s",
        "",
        "54 packages are looking for funding",
        "  run `npm fund` for details",
        "",
        "found 0 vulnerabilities",
    ]
)
