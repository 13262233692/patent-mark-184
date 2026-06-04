from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float = Field(..., description="Left x coordinate")
    y1: float = Field(..., description="Top y coordinate")
    x2: float = Field(..., description="Right x coordinate")
    y2: float = Field(..., description="Bottom y coordinate")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> float:
        return self.width * self.height


class MarkRegion(BaseModel):
    bbox: BoundingBox
    confidence: float = Field(..., ge=0.0, le=1.0)
    region_type: str = Field(default="number", description="Region type: number or leader_line")
    line_style: str = Field(default="solid", description="Line style: solid, dashed, dotted, dash_dot")
    line_confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence of line style classification")
    dash_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Ratio of gap to total line length (0=solid)")
    cropped_image_b64: Optional[str] = None


class OCRResult(BaseModel):
    mark_number: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    text: str = Field(default="", description="Raw OCR recognized text")


class MarkDescription(BaseModel):
    mark_number: str
    description: str
    source_text: str = Field(default="", description="Original text fragment from specification")


class AssociationResult(BaseModel):
    mark_number: str
    description: str
    ocr_confidence: float
    detection_confidence: float
    bbox: BoundingBox
    leader_lines: list[BoundingBox] = Field(default_factory=list)
    leader_line_styles: list[str] = Field(default_factory=list, description="Line styles for each leader line")


class DrawingParseResult(BaseModel):
    image_width: int
    image_height: int
    preprocessed: bool = False
    regions_count: int = 0


class ProcessResult(BaseModel):
    task_id: str
    drawing_info: DrawingParseResult
    detected_marks: list[MarkRegion] = Field(default_factory=list)
    ocr_results: list[OCRResult] = Field(default_factory=list)
    associations: list[AssociationResult] = Field(default_factory=list)
    mark_list: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class UploadResponse(BaseModel):
    task_id: str
    filename: str
    message: str


class AssociateRequest(BaseModel):
    task_id: str
    specification_text: str


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: str
    version: str
    model_loaded: bool
