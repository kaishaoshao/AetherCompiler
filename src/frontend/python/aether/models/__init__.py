"""Compatibility namespace forwarding `aether.models` -> top-level `models/`."""
from pathlib import Path
_MODELS_DIR = Path(__file__).resolve().parents[5] / "models"
__path__ = [str(_MODELS_DIR)]
_init_py = _MODELS_DIR / "__init__.py"
if _init_py.is_file():
    exec(compile(_init_py.read_text(encoding="utf-8"), str(_init_py), "exec"), globals())
