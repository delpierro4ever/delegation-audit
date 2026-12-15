"""Text sanitization helpers for anonymizing worker artifacts and episode prompts."""

from __future__ import annotations

import re
from pathlib import Path

BRAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"gpt-[0-9a-z.-]+", re.IGNORECASE),
    re.compile(r"\bopenai\b", re.IGNORECASE),
    re.compile(r"claude-[0-9a-z.-]+", re.IGNORECASE),
    re.compile(r"\bclaude\b", re.IGNORECASE),
    re.compile(r"gemini-[0-9a-z.-]+", re.IGNORECASE),
    re.compile(r"\bgemini\b", re.IGNORECASE),
    re.compile(r"nemotron[0-9a-z./:-]*", re.IGNORECASE),
    re.compile(r"gemma[0-9a-z./:-]*", re.IGNORECASE),
    re.compile(r"\bopenrouter\b", re.IGNORECASE),
)

HOST_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/(?:home|Users)/[^\s\"'`)\]}]+/\.venv/bin/pytest\b"), "pytest"),
    (re.compile(r"/(?:home|Users)/[^\s\"'`)\]}]+/\.venv/bin/python[0-9.]*\b"), "python"),
    (re.compile(r"/(?:home|Users)/[^\s\"'`)\]}]+"), "<host-path>"),
    (re.compile(r"/tmp/tmp[a-zA-Z0-9_]+/"), "./"),
    (re.compile(r"/tmp/tmp[a-zA-Z0-9_]+"), "."),
    (re.compile(r"\.venv/bin/"), ""),
)


def scrub_text(
    text: str,
    workspace_dir: Path | None = None,
    episode_id_map: dict[str, str] | None = None,
) -> str:
    """Remove host path prefixes, internal episode ordinal IDs, and model brand names."""
    if not text:
        return text
    out = text
    if workspace_dir is not None:
        ws_str = str(workspace_dir.resolve())
        out = out.replace(ws_str + "/", "./").replace(ws_str, ".")
    for pat, repl in HOST_PATH_PATTERNS:
        out = pat.sub(repl, out)
    if episode_id_map:
        for old_id, pub_id in episode_id_map.items():
            out = re.sub(rf"\b{re.escape(old_id)}\b", pub_id, out)
    for pat in BRAND_PATTERNS:
        out = pat.sub("worker-model", out)
    return out
