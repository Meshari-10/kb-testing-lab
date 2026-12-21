import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = ROOT / "demo"
SOURCE_ROOT = Path(os.environ.get("KB_SOURCE_ROOT", str(DEMO_ROOT))).expanduser().resolve()
DATA = ROOT / ".lab-data"
INDEX_PATH = DATA / "index.npz"
E5_DIR = DATA / "multilingual-e5-small"
E5_REPO = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_TOKEN_BUDGET = 256
OLLAMA_MODEL = "qwen2.5:1.5b"
TOP_K = 5

SUPPLEMENTAL_GROUPS = {"background": "Background", "glossary": "Glossary"}

# Explicit document-path grants for two synthetic roles. Unmatched paths are denied.
ROLE_GRANTS = {
    "Workshop reader": ("knowledge-base/",),
    "Shared reader": ("knowledge-base/shared/",),
}
DEFAULT_ROLE = "Workshop reader"
APPROVED_STATUSES = {"approved", "published"}
