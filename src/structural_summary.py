"""Outline of a source file with its imports, classes and function signatures."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from .text_files import without_byte_order_mark

_LANGUAGES = {
    extension: language
    for language, extensions in {
        "python": ".py .pyi",
        "javascript": ".js .jsx .mjs .cjs",
        "typescript": ".ts .tsx .mts .cts",
        "go": ".go",
        "rust": ".rs",
        "java": ".java",
        "kotlin": ".kt .kts",
        "csharp": ".cs",
        "php": ".php",
        "swift": ".swift",
        "c": ".c .h",
        "cpp": ".cpp .cc .cxx .hpp",
    }.items()
    for extension in extensions.split()
}

# Words that can come before a declaration in languages such as Java, C#, TypeScript, Rust or Kotlin.
_MODIFIERS = (
    r"(?:(?:export|default|declare|public|private|protected|internal|fileprivate|static|final|"
    r"abstract|sealed|partial|open|data|inline|override|virtual|async|suspend|unsafe|extern|const|"
    r"pub(?:\([^()\n]{1,40}\))?)[ \t]+)"
)
_CLASS_WORDS = r"(?:class|struct|interface|type|enum|trait|record|object|protocol)"
_CLASS_RE = re.compile(
    rf"^[ \t]*{_MODIFIERS}*{_CLASS_WORDS}[ \t]+(\w+)",
    re.MULTILINE,
)
_FUNCTION_RE = re.compile(
    # A keyword, such as "def load" or "func (s *Server) Start"
    rf"^[ \t]*{_MODIFIERS}*(?:def|function[ \t]*\*?|func|fun|fn)[ \t]+(?:\([^()\n]*\)[ \t]*)?(\w+)|"
    # A function with a name in JavaScript: "const load = async (id) =>"
    rf"^[ \t]*{_MODIFIERS}?(?:const|let|var)[ \t]+(\w+)[ \t]*=[ \t]*(?:async\b[ \t]*)?"
    r"(?:function\b|\w+[ \t]*=>|\([^()\n]*\)[ \t]*(?::[^=\n]{1,200})?=>)|"
    # A method with a modifier in Java or C#: "public static int load("
    rf"^[ \t]*{_MODIFIERS}+(?!{_CLASS_WORDS}\b)(?:[\w<>\[\],.? ]{{1,100}}[ \t])?(\w+)[ \t]*\(",
    re.MULTILINE,
)
_IMPORT_RE = re.compile(
    r"^(?:(?:import|from|use|using|require|include|#[ \t]*include)\b[^\n]+|"
    r"(?:const|let|var)[ \t][^=\n]{1,200}=[ \t]*require[ \t]*\([^\n]+)",
    re.MULTILINE,
)
_SYMBOL_RE = re.compile(r"^[ \t]*(?:async )?(?:def|class) \w", re.MULTILINE)


@dataclass
class StructuralSummary:
    """Outline of a source file. The token counts are estimates of one token per four characters."""

    file_path: str
    language: str
    line_count: int
    symbol_count: int
    summary_text: str
    summary_tokens: int
    original_tokens: int
    savings_pct: float


def generate_structural_summary(code: str, file_path: str = "") -> StructuralSummary:
    """Return the outline of a source file.

    Python files are parsed. Their outline contains the imports, the classes with annotated fields
    and method signatures, the functions and the constants of the module. ``...`` replaces the
    bodies and values. For other languages, and for Python files with syntax errors, regular
    expressions find the names of the classes and functions.

    Args:
        code: Content of the file
        file_path: Path of the file. Its extension selects the language.
    """
    code = without_byte_order_mark(code)
    language = _detect_language(file_path)
    line_count = _count_lines(code)
    original_tokens = len(code) // 4

    if language == "python":
        summary_text = _summarize_python(code, file_path)
    else:
        summary_text = _summarize_generic(code, file_path)

    summary_tokens = len(summary_text) // 4
    symbol_count = len(_SYMBOL_RE.findall(summary_text))
    savings_pct = round((original_tokens - summary_tokens) / max(1, original_tokens) * 100, 1)

    return StructuralSummary(
        file_path=file_path,
        language=language,
        line_count=line_count,
        symbol_count=symbol_count,
        summary_text=summary_text,
        summary_tokens=summary_tokens,
        original_tokens=original_tokens,
        savings_pct=savings_pct,
    )


def _count_lines(code: str) -> int:
    """Count lines like an editor. A form feed or U+2028 does not start a line."""
    parts = re.split(r"\r\n|\r|\n", code)
    return len(parts) if parts[-1] else len(parts) - 1


def _detect_language(file_path: str) -> str:
    ext = Path(file_path).suffix.lower() if file_path else ""
    return _LANGUAGES.get(ext, "unknown")


def _summarize_python(code: str, file_path: str) -> str:
    """Return the outline of Python code."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, MemoryError, ValueError):
        return _summarize_generic(code, file_path)

    lines = []
    name = Path(file_path).name if file_path else "module"
    line_count = len(code.splitlines())

    lines.append(f"# {name} ({line_count} lines)")
    lines.append("")

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            names = [a.name for a in node.names]
            if len(names) <= 3:
                imports.append(f"from {module} import {', '.join(names)}")
            else:
                imports.append(f"from {module} import ({len(names)} names)")

    if imports:
        imports = list(dict.fromkeys(imports))
        simple = [i for i in imports if not i.startswith("from ")]
        from_imports = [i for i in imports if i.startswith("from ")]
        if simple:
            lines.append(f"import {', '.join(simple)}")
        lines.extend(from_imports)
        lines.append("")

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            lines.extend(_summarize_class(node))
            lines.append("")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _function_signature(node)
            lines.append(f"{sig}: ...")
        elif isinstance(node, ast.Assign):
            # Names in uppercase are constants.
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    lines.append(f"{target.id} = ...")

    return "\n".join(lines).strip()


def _summarize_class(node: ast.ClassDef) -> list[str]:
    """Return the lines for a class with its bases, annotated fields and method signatures."""
    lines = []

    bases = [_name_str(b) for b in node.bases]
    base_str = f"({', '.join(bases)})" if bases else ""
    lines.append(f"class {node.name}{base_str}:")

    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            ann = _annotation_str(item.annotation)
            if item.value is not None:
                lines.append(f"    {item.target.id}: {ann} = ...")
            else:
                lines.append(f"    {item.target.id}: {ann}")

    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _function_signature(item, indent=4)
            lines.append(f"{sig}: ...")

    if len(lines) == 1:
        lines.append("    ...")

    return lines


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: int = 0) -> str:
    """Return the signature of a function with its type annotations. Default values become ...."""
    prefix = " " * indent
    async_prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""

    args = node.args
    positional = [*args.posonlyargs, *args.args]
    # The default values belong to the last positional parameters.
    first_default = len(positional) - len(args.defaults)
    params = [_parameter_str(arg, i >= first_default) for i, arg in enumerate(positional)]
    if args.posonlyargs:
        params.insert(len(args.posonlyargs), "/")

    if args.vararg:
        params.append("*" + _parameter_str(args.vararg))
    elif args.kwonlyargs:
        params.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(_parameter_str(arg, default is not None))

    if args.kwarg:
        params.append("**" + _parameter_str(args.kwarg))

    ret = ""
    if node.returns:
        ret = f" -> {_annotation_str(node.returns)}"

    return f"{prefix}{async_prefix}def {node.name}({', '.join(params)}){ret}"


def _parameter_str(arg: ast.arg, has_default: bool = False) -> str:
    """Return a parameter with its annotation, followed by "= ..." if it has a default value."""
    annotation = f": {_annotation_str(arg.annotation)}" if arg.annotation else ""
    return f"{arg.arg}{annotation}{' = ...' if has_default else ''}"


def _annotation_str(node: ast.expr) -> str:
    """Return the source text of an annotation, or "Any" if it cannot be created."""
    try:
        return ast.unparse(node)
    except Exception:
        return "Any"


def _name_str(node: ast.expr) -> str:
    """Return the source text of a base class, or "?" if it cannot be created."""
    try:
        return ast.unparse(node)
    except Exception:
        if isinstance(node, ast.Name):
            return node.id
        return "?"


def _summarize_generic(code: str, file_path: str) -> str:
    """Return the names of the classes and functions in code of any language.

    The outline contains at most ten import lines.
    """
    lines = []
    name = Path(file_path).name if file_path else "file"
    lines.append(f"# {name} ({_count_lines(code)} lines)")
    lines.append("")

    imports = _IMPORT_RE.findall(code)
    if imports:
        for imp in imports[:10]:
            lines.append(imp.strip())
        if len(imports) > 10:
            lines.append(f"# ... and {len(imports) - 10} more imports")
        lines.append("")

    for cls in _CLASS_RE.findall(code):
        lines.append(f"class {cls}: ...")

    for match in _FUNCTION_RE.finditer(code):
        lines.append(f"def {match.group(match.lastindex or 0)}(...): ...")

    return "\n".join(lines).strip()
