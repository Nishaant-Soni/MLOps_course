"""Pydantic request/response models for the Wine API."""
from pydantic import BaseModel, ConfigDict, Field

from config import MAX_BATCH_SIZE
from data import FEATURE_NAMES

EXAMPLE_WINE = {
    "alcohol": 13.2,
    "malic_acid": 1.78,
    "ash": 2.14,
    "alcalinity_of_ash": 11.2,
    "magnesium": 100,
    "total_phenols": 2.65,
    "flavanoids": 2.76,
    "nonflavanoid_phenols": 0.26,
    "proanthocyanins": 1.28,
    "color_intensity": 4.38,
    "hue": 1.05,
    "od280_od315_of_diluted_wines": 3.4,
    "proline": 1050,
}


class WineFeatures(BaseModel):
    """
    Chemical analysis of one wine sample. Every field is required, must be
    numeric and must fall inside a physically plausible range; unknown fields
    are rejected (extra="forbid"). Violations return HTTP 422.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_WINE]})

    alcohol: float = Field(..., gt=0, le=20, description="Alcohol, % by volume")
    malic_acid: float = Field(..., ge=0, le=10, description="Malic acid, g/L")
    ash: float = Field(..., ge=0, le=5, description="Ash, g/L")
    alcalinity_of_ash: float = Field(..., ge=0, le=50, description="Alcalinity of ash")
    magnesium: float = Field(..., ge=0, le=250, description="Magnesium, mg/L")
    total_phenols: float = Field(..., ge=0, le=6)
    flavanoids: float = Field(..., ge=0, le=8)
    nonflavanoid_phenols: float = Field(..., ge=0, le=1.5)
    proanthocyanins: float = Field(..., ge=0, le=5)
    color_intensity: float = Field(..., ge=0, le=20)
    hue: float = Field(..., ge=0, le=3)
    od280_od315_of_diluted_wines: float = Field(..., ge=0, le=5)
    proline: float = Field(..., ge=0, le=2500)

    def to_row(self) -> list[float]:
        """Order features exactly as the model was trained."""
        return [getattr(self, name) for name in FEATURE_NAMES]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    samples: list[WineFeatures] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class Prediction(BaseModel):
    label: int = Field(..., description="Predicted class index (0, 1, 2)")
    cultivar: str = Field(..., description="Human-readable class name")
    confidence: float = Field(..., description="Probability of the predicted class")
    probabilities: dict[str, float]
    warnings: list[str] = Field(default_factory=list, description="Out-of-training-range notices")


class PredictionResponse(Prediction):
    model_version: str


class BatchPredictionResponse(BaseModel):
    model_version: str
    count: int
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow "model_*" field names

    model_name: str
    model_version: str
    trained_at: str
    algorithm: str
    sklearn_version: str
    feature_names: list[str]
    class_names: list[str]
    n_train_samples: int
    n_test_samples: int
    metrics: dict[str, float]


class ReloadResponse(BaseModel):
    status: str
    previous_version: str | None
    current_version: str
