"""Find the Python of the project's virtual environment and run tools with it.

The install and update scripts create the environment in ``.venv`` and keep
it in step with ``pyproject.toml``. The GUI runs conversions and trainings
with that Python directly instead of through ``uv run``. Each ``uv run``
starts the uv executable again just to find the same environment, and
security software may stop or report the unsigned uv executable each time.
"""

from __future__ import annotations

import os
from pathlib import Path


def venv_python(project_root: Path) -> Path | None:
    """The Python of ``project_root/.venv``, or None if there is none.

    Also None when ``UV_PROJECT_ENVIRONMENT`` names another environment for the
    project: ``uv run`` uses that one, not ``.venv``.
    """
    if os.environ.get("UV_PROJECT_ENVIRONMENT"):
        return None
    venv = Path(project_root) / ".venv"
    python = venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"
    return python if python.is_file() else None


def with_venv(env: dict[str, str], python: Path) -> dict[str, str]:
    """``env`` as an activated environment of ``python`` would have it.

    Puts the environment's script folder first on PATH, so that its programs
    (e.g. yt-dlp) are found, and sets VIRTUAL_ENV, as ``uv run`` and the
    environment's activate script do. Changes and returns ``env``.
    """
    scripts = Path(python).parent
    env["VIRTUAL_ENV"] = str(scripts.parent)
    path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([str(scripts), path]) if path else str(scripts)
    return env
