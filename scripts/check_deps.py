#!/usr/bin/env python
"""Verify every third-party import is declared in requirements.txt.

The original requirements.txt was missing gradio, sentence-transformers, numpy,
ragas, datasets, langchain-openai and pytesseract — a clean install could not
start the app. This script makes that failure mode visible in CI.

    python scripts/check_deps.py
"""

import ast
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

# Import name -> distribution name, where they differ.
IMPORT_TO_PACKAGE = {
    "dotenv": "python-dotenv",
    "fitz": "pymupdf",
    "pymupdf": "pymupdf",
    "pymupdf4llm": "pymupdf4llm",
    "qdrant_client": "qdrant-client",
    "sentence_transformers": "sentence-transformers",
    "langchain_core": "langchain-core",
    "langchain_google_genai": "langchain-google-genai",
    "langchain_qdrant": "langchain-qdrant",
    "langchain_text_splitters": "langchain-text-splitters",
    "langgraph": "langgraph",
    "langfuse": "langfuse",
    "yaml": "pyyaml",
    "PIL": "pillow",
}

SEARCH_DIRS = ["project", "scripts", "evals", "tests"]


def local_modules() -> set:
    """First-party modules: every top-level .py file and package in SEARCH_DIRS.

    Derived from the tree rather than listed by hand, so adding a module
    (e.g. a test helper) cannot be misreported as a missing dependency.
    """
    names = set()
    for directory in SEARCH_DIRS:
        for entry in (_ROOT / directory).iterdir():
            if entry.suffix == ".py":
                names.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").exists():
                names.add(entry.name)
    return names


def top_level_imports(path: Path) -> set:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        print(f"  SYNTAX ERROR in {path}: {exc}")
        return set()

    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def declared_packages() -> set:
    """Read both the runtime and the dev requirements — test-only deps such as
    pytest legitimately live in requirements-dev.txt."""
    text = ""
    for name in ("requirements.txt", "requirements-dev.txt"):
        path = _ROOT / name
        if path.exists():
            text += path.read_text(encoding="utf-8") + "\n"
    packages = set()
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        name = line.split("==")[0].split(">=")[0].split("<")[0].split("[")[0].strip()
        packages.add(name.lower().replace("_", "-"))
    return packages


def main() -> int:
    declared = declared_packages()
    stdlib = set(sys.stdlib_module_names)
    local = local_modules()

    used, sources = set(), {}
    for directory in SEARCH_DIRS:
        for path in sorted((_ROOT / directory).rglob("*.py")):
            for name in top_level_imports(path):
                used.add(name)
                sources.setdefault(name, []).append(str(path.relative_to(_ROOT)))

    missing = {}
    for name in sorted(used):
        if name in stdlib or name in local or name.startswith("_"):
            continue
        package = IMPORT_TO_PACKAGE.get(name, name).lower().replace("_", "-")
        if package not in declared:
            missing[name] = (package, sources[name])

    if missing:
        print("MISSING from requirements.txt / requirements-dev.txt:\n")
        for name, (package, files) in missing.items():
            print(f"  import {name:<28} -> add '{package}'")
            for f in sorted(set(files))[:4]:
                print(f"      used in {f}")
        return 1

    print(f"OK — all {len(used)} imports across {len(SEARCH_DIRS)} directories are declared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
