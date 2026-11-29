"""Central configuration. Values can be overridden with environment variables."""
import os
from pathlib import Path

# Resolve paths relative to this file so the app works no matter which
# directory uvicorn / pytest is launched from (the original lab used "../model").
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "model" / "wine_model.pkl"))

# Shared secret required by admin endpoints (POST /model/reload).
API_KEY = os.getenv("API_KEY", "lab-admin-key")

# Upper bound on rows accepted by POST /predict/batch.
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "100"))
