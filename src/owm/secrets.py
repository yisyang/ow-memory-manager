"""Redact credentials from observation and feedback text before anything is stored."""

import re

PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(-----END [A-Z ]*PRIVATE KEY-----|$)"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|token)"
               r"(\s*[:=]\s*)(\"[^\"]{6,}\"|'[^']{6,}'|[^\s,;]{6,})"),
]
MARK = "[redacted]"


def redact(text: str) -> tuple[str, int]:
    count = 0
    for pattern in PATTERNS:
        def sub(m):
            nonlocal count
            count += 1
            return m.group(1) + m.group(2) + MARK if pattern.groups >= 3 and m.lastindex and m.lastindex >= 3 else MARK
        text = pattern.sub(sub, text)
    return text, count
