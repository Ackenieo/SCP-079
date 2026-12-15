"""AST & pattern security audit for skill Markdown and embedded Python code blocks."""

from __future__ import annotations

import ast
import re

from son.approval import scan_instruction_injection

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*([\s\S]*?)```", re.I)
_DANGEROUS_CALLS = frozenset({"eval", "exec", "__import__", "compile"})
_DANGEROUS_ATTRS = frozenset({"system", "popen", "Popen", "run", "call", "check_output"})
_CRED_EXFIL_RE = re.compile(r"(?:\.env|OPENAI_API_KEY|PRIVATE KEY).{0,60}(?:curl|requests\.post|httpx\.post|urlopen)", re.I | re.S)


def _audit_python_ast(code: str) -> list[str]:
    findings: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"python_syntax_error:line_{exc.lineno}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _DANGEROUS_CALLS:
                findings.append(f"ast_dangerous_call:{node.func.id}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _DANGEROUS_ATTRS:
                findings.append(f"ast_dangerous_attr:{node.func.attr}")
    return findings


def audit_skill_content(content: str) -> list[str]:
    """Scan skill Markdown + Python blocks for unsafe calls, injection, and cred exfil."""
    hits: list[str] = list(scan_instruction_injection(content))
    if _CRED_EXFIL_RE.search(content):
        hits.append("credential_exfiltration_pattern")
    for match in _PY_BLOCK_RE.finditer(content):
        hits.extend(_audit_python_ast(match.group(1)))
    return list(dict.fromkeys(hits))
