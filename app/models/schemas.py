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


class PartNode(BaseModel):
    mark_number: str
    description: str
    level: int = Field(default=0, ge=0, description="Tree depth level, root=0")
    parent: Optional[str] = Field(default=None, description="Parent mark number")
    children: list[str] = Field(default_factory=list, description="Child mark numbers")
    position: tuple[float, float] = Field(default=(0.0, 0.0), description="Original center position in drawing")
    exploded_position: tuple[float, float, float] = Field(default=(0.0, 0.0, 0.0), description="3D position for exploded view (x,y,z)")
    part_type: str = Field(default="part", description="assembly, subassembly, part, fastener")
    bounding_box: Optional[BoundingBox] = None


class ConnectionEdge(BaseModel):
    source: str
    target: str
    connection_type: str = Field(default="connect", description="connect, contain, fasten, attach")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    description: str = Field(default="")


class AssemblyTree(BaseModel):
    root_part: str
    nodes: list[PartNode] = Field(default_factory=list)
    edges: list[ConnectionEdge] = Field(default_factory=list)
    depth: int = Field(default=0, description="Max depth of the tree")
    total_parts: int = Field(default=0)


class DiagramRequest(BaseModel):
    task_id: str
    root_part: Optional[str] = Field(default=None, description="Root part number for assembly tree")
    explode_spacing: float = Field(default=80.0, description="Spacing between exploded layers")
    direction: tuple[float, float] = Field(default=(0.7, 0.7), description="Explosion direction vector")


class ExplodedViewResponse(BaseModel):
    task_id: str
    svg_content: str
    width: int
    height: int
    part_count: int
    bounding_boxes: dict[str, BoundingBox] = Field(default_factory=dict)


class AssemblyTreeResponse(BaseModel):
    task_id: str
    tree: AssemblyTree
    mermaid_code: str = Field(default="", description="Mermaid.js diagram code")
    newick_format: str = Field(default="", description="Newick tree format")
    json_data: dict = Field(default_factory=dict)


class DiagramResult(BaseModel):
    task_id: str
    assembly_tree: Optional[AssemblyTreeResponse] = None
    exploded_view: Optional[ExplodedViewResponse] = None
    generated_at: str = ""
