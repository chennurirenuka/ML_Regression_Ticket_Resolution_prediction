from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sample_tickets_full_features.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessor.joblib"
LINEAR_MODEL_PATH = ARTIFACT_DIR / "linear_regression.joblib"
XGB_MODEL_PATH = ARTIFACT_DIR / "xgboost_regressor.joblib"
BEST_MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

TARGET_COLUMN = "resolution_time_hours"

NUMERIC_FEATURES = [
    "month",
    "is_weekend",
    "reopened_count",
    "reassignment_count",
    "has_knowledge_article",
    "kb_article_views",
    "user_wait_time_hours",
    "ticket_age_hours",
    "past_similar_avg_resolution_hours",
    "number_of_related_incidents",
    "assigned_agent_experience_months",
    "backlog_queue_size",
    "sla_target_hours",
    "sentiment_score",
    "description_length",
    "attachment_count",
]

CATEGORICAL_FEATURES = [
    "priority",
    "category",
    "subcategory",
    "channel",
    "assignment_group",
    "location",
    "impact",
    "urgency",
    "requester_seniority",
    "shift",
    "day_of_week",
    "business_service_criticality",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
RANDOM_STATE = 42
TEST_SIZE = 0.2
