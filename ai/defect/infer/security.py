"""Explainable C risk checks. These are review signals, not a security proof."""

import re


# Keep newlines and offsets intact so findings point to the original source.
_TOKEN = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def strip_comments(code: str) -> str:
    """Remove comments without changing strings or source line numbers."""
    return _TOKEN.sub(
        lambda m: re.sub(r"[^\n]", " ", m[0]) if m[0].startswith(("//", "/*")) else m[0],
        code,
    )


def analyze_security(code: str) -> list[dict]:
    """Return independent findings; an unrelated guard never cancels a sink.

    SQL formatting remains risky even when snprintf prevents buffer overflow.
    This deliberately small lexical checker does not perform data-flow analysis.
    """
    source = strip_comments(code)
    executable = _TOKEN.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), source)
    findings = []
    for match in re.finditer(r"\b(strcpy|strcat|gets|sprintf)\s*\(", executable):
        findings.append({
            "rule_id": "C-UNBOUNDED-COPY", "cwe": "CWE-120", "severity": "high",
            "line": source.count("\n", 0, match.start()) + 1,
            "message": f"{match[1]} has no destination size argument; review bounds.",
            "fix_hint": "Use an explicit capacity and reject truncation or overflow.",
        })
    for match in re.finditer(r'"(?:\\.|[^"\\])*"', source):
        if re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", match[0], re.I) and "%s" in match[0]:
            findings.append({
                "rule_id": "C-SQL-FORMAT", "cwe": "CWE-89", "severity": "high",
                "line": source.count("\n", 0, match.start()) + 1,
                "message": "SQL text contains a string interpolation placeholder.",
                "fix_hint": "Bind user values through a database parameter API; bounded formatting alone does not prevent injection.",
            })
    return findings
