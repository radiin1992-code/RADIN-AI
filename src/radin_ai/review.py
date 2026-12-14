"""Conservative, read-only static review for Python project files."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from .workspace import list_project_files, read_project_file

DANGEROUS_CALLS = {
    "eval": ("high", "Dynamic evaluation can execute attacker-controlled input."),
    "exec": ("high", "Dynamic execution can run arbitrary Python code."),
    "compile": ("medium", "Dynamic compilation should be reviewed for untrusted input."),
    "os.system": ("high", "Shell command execution can enable command injection."),
    "os.popen": ("high", "Shell command execution can enable command injection."),
    "subprocess.Popen": ("medium", "Review subprocess arguments and avoid shell=True."),
    "subprocess.run": ("medium", "Review subprocess arguments and avoid shell=True."),
    "subprocess.call": ("medium", "Review subprocess arguments and avoid shell=True."),
    "pickle.load": ("high", "Unpickling untrusted data can execute code."),
    "pickle.loads": ("high", "Unpickling untrusted data can execute code."),
    "yaml.load": ("high", "Unsafe YAML loaders can construct arbitrary Python objects."),
}
SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def _dotted_name(node: ast.AST, aliases: dict[str, str] | None = None) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        root = (aliases or {}).get(node.id, node.id)
        parts.append(root)
        return ".".join(reversed(parts))
    return None


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                local_name = item.asname or item.name.split(".", 1)[0]
                aliases[local_name] = item.name if item.asname else local_name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                if item.name == "*":
                    continue
                aliases[item.asname or item.name] = f"{node.module}.{item.name}"
    return aliases


def review_python_source(source: str, path: str = "<memory>") -> list[dict]:
    findings = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [{
            "path": path, "line": exc.lineno or 1, "severity": "error",
            "rule": "python.syntax", "message": f"Python syntax error: {exc.msg}",
        }]

    aliases = _import_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted_name(node.func, aliases)
            if name in DANGEROUS_CALLS:
                severity, message = DANGEROUS_CALLS[name]
                findings.append({
                    "path": path, "line": node.lineno, "severity": severity,
                    "rule": "python." + name, "message": message,
                })
            if name and name.startswith("subprocess.") and any(
                keyword.arg == "shell" and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True for keyword in node.keywords
            ):
                findings.append({
                    "path": path, "line": node.lineno, "severity": "high",
                    "rule": "python.subprocess.shell_true",
                    "message": "shell=True can turn untrusted arguments into shell commands.",
                })

    for line_number, line in enumerate(source.splitlines(), 1):
        if any(pattern.search(line) for pattern in SECRET_PATTERNS):
            findings.append({
                "path": path, "line": line_number, "severity": "high",
                "rule": "secrets.possible_token",
                "message": "Possible credential marker found; rotate exposed credentials and remove them from history.",
            })
    return sorted(findings, key=lambda item: (item["line"], item["rule"]))


def review_project(root: str | Path, limit: int = 300) -> list[dict]:
    findings = []
    for relative in list_project_files(root, limit=limit):
        if Path(relative).suffix.lower() != ".py":
            continue
        try:
            source = read_project_file(root, relative)
        except (OSError, UnicodeError, ValueError):
            continue
        findings.extend(review_python_source(source, relative))
    return sorted(findings, key=lambda item: (item["path"], item["line"], item["rule"]))


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    findings = review_project(args.root, args.limit)
    print(json.dumps({"finding_count": len(findings), "findings": findings}, indent=2))
    if any(item["severity"] in {"high", "error"} for item in findings):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
