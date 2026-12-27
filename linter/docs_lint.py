"""Docs linter: every rule a linter can report needs an entry in docs/index.html, in English and German.

Usage:
    uv run python linter/docs_lint.py
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from common import Issue

LINTER_DIR = Path(__file__).resolve().parent
DOCS = LINTER_DIR.parent / "docs" / "index.html"


def reported_rules(linter_dir: Path) -> dict[str, str]:
    """Rule id -> file that reports it, from the Issue(severity, rule, ...) calls in the source."""
    rules: dict[str, str] = {}
    for path in sorted(linter_dir.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Issue":
                rules.setdefault(ast.literal_eval(node.args[1]), path.name)
    return rules


def documented_rules(html: str) -> dict[str, str]:
    """Rule id -> text of its entry in the RULES list."""
    entries = html.split("const RULES = [", 1)[1].split("\n];", 1)[0]
    return {m[1]: m[2] for m in re.finditer(r'^    id: "([\w-]+)"(.*?)^  \}', entries, re.M | re.S)}


def lint_docs(linter_dir: Path, html: str) -> list[Issue]:
    rules, docs = reported_rules(linter_dir), documented_rules(html)
    issues = [Issue("ERROR", "rule-docs", rules[r], f"{r} has no entry in the docs") for r in rules if r not in docs]
    for rule, entry in docs.items():
        if rule not in rules:
            issues.append(Issue("ERROR", "rule-docs", DOCS.name, f"{rule} is in the docs, but no linter reports it"))
        # title, desc and limit each need both languages
        missing = [lang for lang in ("en", "de") if len(re.findall(rf'\b{lang}: "[^"]', entry)) != 3]
        if missing:
            issues.append(Issue("ERROR", "rule-docs", DOCS.name, f"{rule} is incomplete in {' and '.join(missing)}"))
    return issues


def main() -> int:
    issues = lint_docs(LINTER_DIR, DOCS.read_text(encoding="utf-8"))
    print(f"=== Docs Lint: {DOCS.name} ===\n{len(reported_rules(LINTER_DIR))} rules\n")
    for i in issues:
        print(f"[{i.severity}] {i.rule} ({i.location}): {i.message}")
    if not issues:
        print("PASS: 0 errors, 0 warnings")
    print(f"\nSummary: {len(issues)} error(s), 0 warning(s)")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
