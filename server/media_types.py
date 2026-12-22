"""Supported media file types and the prompt path matcher.

Kept free of heavy imports so the per-prompt hook can use it cheaply.
"""

from __future__ import annotations

import re

MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mpeg": "video/mpeg",
    ".pdf": "application/pdf",
}

_MEDIA_EXT_PATTERN = "|".join(re.escape(ext.lstrip(".")) for ext in sorted(MEDIA_TYPES))
PROMPT_MEDIA_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_://.-])([A-Za-z0-9_./-]+\.(?:{_MEDIA_EXT_PATTERN}))(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)
