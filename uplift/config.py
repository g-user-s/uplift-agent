"""Proje genelinde kullanılan sabitler."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT / "data" / "customers.csv"

# Segment eşikleri
PERSUADABLE_UPLIFT = 0.10      # uplift >= bu değer → Persuadable
DO_NOT_DISTURB_UPLIFT = -0.05  # uplift <= bu değer → Do Not Disturb
SURE_THING_BASELINE = 0.50     # kalanlar: p_control >= bu değer → Sure Thing, değilse Lost Cause

# Ekonomi varsayımları
COST_PER_MESSAGE_TL = 5.0
AVG_ORDER_VALUE_TL = 250.0

SEGMENTS = ["Persuadable", "Sure Thing", "Lost Cause", "Do Not Disturb"]

FEATURES = [
    "age",
    "tenure_months",
    "monthly_spend",
    "num_products",
    "last_campaign_response",
    "channel_preference",
    "churn_risk_score",
    "satisfaction_score",
]

MODEL_NAME = "claude-opus-5-5"
