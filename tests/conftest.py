"""Keep offline test calls and state files independent of the panel's saved demo."""
import os
import tempfile
from pathlib import Path

# Applied before test module imports (several services bind their default path at import).
_test_outputs = tempfile.TemporaryDirectory(prefix="fleetsignal-test-")
os.environ.update({
    "FLEETSIGNAL_OUTPUT_DIR": _test_outputs.name,
    "LLM_MODE": "mock",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "ANONYMIZED_TELEMETRY": "False",
    "TOKENIZERS_PARALLELISM": "false",
})
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fleetsignal-mpl"))
