"""The one result contract every check returns, whatever model is behind it."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RunStatus = Literal["queued", "running", "completed", "not_applicable", "unsupported", "failed", "cancelled"]
Interpretation = Literal["signals_found", "no_signals_found", "inconclusive", "informational"]
RefType = Literal["whole_file", "time_range", "video_frame", "image_region", "text_span", "metadata_field"]

TERMINAL = {"completed", "not_applicable", "unsupported", "failed", "cancelled"}


class Ref(BaseModel):
    """Points at the exact part of the evidence a statement is about."""
    model_config = ConfigDict(extra="forbid")
    id: str
    type: RefType
    label: str
    start_s: float | None = None
    end_s: float | None = None
    frame: int | None = None
    face: int | None = None
    box: list[int] | None = None
    char_start: int | None = None
    char_end: int | None = None
    field: str | None = None
    score: float | None = None
    text: str | None = None
    artifact_id: str | None = None
    heatmap_id: str | None = None


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["completed", "not_applicable", "unsupported"] = "completed"
    interpretation: Interpretation | None = None
    summary: str
    scope: str = ""
    score_name: str | None = None
    score_meaning: str | None = None
    calibration: dict | None = None
    refs: list[Ref] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data: dict = Field(default_factory=dict)
