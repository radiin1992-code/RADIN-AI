"""Conservative, read-only static review for Python project files."""
from __future__ import annotations

import ast
from pathlib import Path

from .workspace import list_project_files, read_project_file

DANGEROUS_CALLS = {
    "eval": ("high", "Dynamic evaluation can execute attacker-controlled input."),
    "exec": ("high", "Dynamic execution can run arbitrary Python code."),
    "compile": ("medium", "Dynamic compilation should be reviewed for untrusted input."),
    "os.system": ("high", "Shell command execution can enable command injection."),
    "subprocess.Popen": ("medium", "Review subprocess arguments and avoid shell=True."),
    "subprocess.run": ("medium", "Review subprocess arguments and avoid shell=True."),
    "subprocess.call": ("medium", "Review subprocess arguments and avoid shell=True."),
    "pickle.load": ("high", "Unpickling untrusted data can execute code."),
    "pickle.loads": ("high", "Unpickling untrusted data can execute code."),
    "yaml.load": ("high", "Unsafe YAML loaders can construct arbitrary Python objects."),
}
SECRET_MARKERS = ("ghp_", "github_pat_", "AKIA", "-----BEGIN PRIVATE KEY-----", "sk-")


def _dotted_name(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def review_python_source(source: str, path: str = "<memory>") -> list[dict]:
    findings = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [{
            "path": path, "line": exc.lineno or 1, "severity": "error",
            "rule": "python.syntax", "message": f"Python syntax error: {exc.msg}",
        }]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted_name(node.func)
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
        lowered = line.casefold()
        for marker in SECRET_MARKERS:
            if marker.casefold() in lowered and not line.lstrip().startswith(("#", "*")):
                findings.append({
                    "path": path, "line": line_number, "severity": "high",
                    "rule": "secrets.possible_token",
                    "message": "Possible credential marker found; rotate exposed credentials and remove them from history.",
                })
                break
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
