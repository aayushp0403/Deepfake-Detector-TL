"""Import FIRST in every entry point: keeps all caches inside the project dir."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"

for var, sub in {"HF_HOME": "hf", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg",
                 "PIP_CACHE_DIR": "pip", "MPLCONFIGDIR": "mpl", "GRADIO_TEMP_DIR": "gradio"}.items():
    os.environ.setdefault(var, str(CACHE / sub))   # respects values from env.ps1
    Path(os.environ[var]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
