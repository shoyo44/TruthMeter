"""Secret-safe environment loader for TruthMeter-MM.

Never prints, logs, or embeds API key values in exception messages.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def load_project_env(dotenv_path: Optional[str | Path] = None) -> bool:
    """Load environment variables from ``.env`` without overriding existing values."""
    if dotenv_path is None:
        candidate = Path(__file__).resolve().parent.parent / ".env"
    else:
        candidate = Path(dotenv_path)
    if not candidate.exists():
        return False
    return bool(load_dotenv(dotenv_path=candidate, override=False))


def has_api_key(var_name: str) -> bool:
    """Return True if ``var_name`` is set to a non-empty string in ``os.environ``."""
    val = os.environ.get(var_name)
    return bool(val and val.strip())


def get_api_key(var_name: str, required: bool = True) -> Optional[str]:
    """Retrieve an API key from ``os.environ`` without ever exposing its value."""
    val = os.environ.get(var_name)
    if val and val.strip():
        return val.strip()
    if required:
        raise RuntimeError(
            f"Missing required environment variable: {var_name}. "
            "Configure it in .env or the process environment."
        )
    return None
