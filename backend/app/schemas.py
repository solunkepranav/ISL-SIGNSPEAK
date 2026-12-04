from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ml.features.landmarks import TOTAL_FEATURE_DIM


class PredictRequest(BaseModel):
    static_features: list[float] | None = Field(
        default=None, min_length=TOTAL_FEATURE_DIM, max_length=TOTAL_FEATURE_DIM
    )
    sequence_features: list[list[float]] | None = None
    raw_hands: list[list[list[float]]] | None = None
    handedness: list[str] | None = None
    raw_sequence_hands: list[list[list[list[float]]]] | None = None
    override_category: Literal["ALPHABET", "NUMBER", "WORD", "PHRASE"] | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ensure_input_present(self) -> PredictRequest:
        if (
            self.static_features is None
            and self.raw_hands is None
            and self.raw_sequence_hands is None
        ):
            raise ValueError(
                "Provide either 'static_features' (128-dim), 'raw_hands', or 'raw_sequence_hands'."
            )
        return self


class PredictResponse(BaseModel):
    accepted: bool
    category: str | None
    label: str | None
    router_confidence: float
    expert_confidence: float | None
    reason: str | None = None


class CaptureSampleRequest(BaseModel):
    category: Literal["ALPHABET", "NUMBER", "WORD", "PHRASE"]
    label: str = Field(..., min_length=1, max_length=80)
    static_features: list[float] = Field(
        ..., min_length=TOTAL_FEATURE_DIM, max_length=TOTAL_FEATURE_DIM
    )
    sequence_features: list[list[float]] | None = None
    signer_id: str = Field(default="demo_webcam", min_length=1, max_length=40)
