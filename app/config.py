from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    APP_NAME: str = "Patent Mark Recognition Service"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    HOST: str = "0.0.0.0"
    PORT: int = 8000

    UPLOAD_DIR: str = str(Path(__file__).parent.parent / "uploads")
    RESULT_DIR: str = str(Path(__file__).parent.parent / "results")
    MAX_UPLOAD_SIZE: int = 50 * 1024 * 1024

    YOLO_MODEL_PATH: str = "yolov8n.pt"
    YOLO_CONF_THRESHOLD: float = 0.25
    YOLO_IOU_THRESHOLD: float = 0.45

    OCR_USE_PADDLE: bool = True
    OCR_USE_ANGLE_CLS: bool = True
    OCR_LANG: str = "en"

    MARK_MIN_AREA: int = 50
    MARK_MAX_AREA: int = 10000
    DIGIT_MIN_CONFIDENCE: float = 0.5

    LINE_SOLID_MAX_GAP: int = 10
    LINE_DASHED_MORPH_KERNEL_H: int = 15
    LINE_DASHED_MORPH_KERNEL_V: int = 15
    LINE_DASHED_MAX_GAP: int = 25
    LINE_DOTTED_DILATE_ITERS: int = 2
    LINE_DOTTED_CLOSE_KERNEL: int = 21
    LINE_DOTTED_MAX_GAP: int = 35
    LINE_DASH_DOT_CLOSE_KERNEL_SHORT: int = 9
    LINE_DASH_DOT_CLOSE_KERNEL_LONG: int = 25
    LINE_DASH_DOT_MAX_GAP: int = 30
    LINE_GAP_TOLERANT_MIN_SEG_LENGTH: int = 10
    LINE_GAP_TOLERANT_MAX_PERP_DIST: float = 15.0
    LINE_GAP_TOLERANT_MAX_GAP_RATIO: float = 0.6
    LINE_MERGE_DISTANCE_THRESHOLD: float = 20.0
    LINE_MERGE_IOU_THRESHOLD: float = 0.3
    LINE_CLASSIFY_SOLID_FILL: float = 0.85
    LINE_CLASSIFY_DASHED_FILL: float = 0.7

    SPEC_PATTERN: str = r"(\d+)\s*[：:－--]\s*(.+?)(?=\d+\s*[：:－--]|$)"

    class Config:
        env_file = ".env"
        env_prefix = "PATENT_"


settings = Settings()
