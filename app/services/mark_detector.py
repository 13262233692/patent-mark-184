from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings
from app.models.schemas import BoundingBox, MarkRegion
from app.services.drawing_parser import DrawingParser


class MarkDetector:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or settings.YOLO_MODEL_PATH
        self.conf_threshold = settings.YOLO_CONF_THRESHOLD
        self.iou_threshold = settings.YOLO_IOU_THRESHOLD
        self.yolo_model = None
        self.drawing_parser = DrawingParser()
        self._model_loaded = False

    def load_model(self) -> bool:
        try:
            from ultralytics import YOLO
            model_path = Path(self.model_path)
            if model_path.exists():
                self.yolo_model = YOLO(str(model_path))
                logger.info(f"YOLO model loaded from {self.model_path}")
            else:
                self.yolo_model = YOLO("yolov8n.pt")
                logger.info("YOLO model loaded from default yolov8n")
            self._model_loaded = True
            return True
        except Exception as e:
            logger.warning(f"Failed to load YOLO model: {e}, falling back to CV-based detection")
            self._model_loaded = False
            return False

    @property
    def is_model_loaded(self) -> bool:
        return self._model_loaded

    def detect(self, image: np.ndarray) -> list[MarkRegion]:
        yolo_regions = self._detect_with_yolo(image) if self.yolo_model is not None else []
        cv_regions = self._detect_with_cv(image)
        merged = self._merge_yolo_and_cv_results(yolo_regions, cv_regions)
        return merged

    def _detect_with_yolo(self, image: np.ndarray) -> list[MarkRegion]:
        results = self.yolo_model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        regions: list[MarkRegion] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                bbox = BoundingBox(
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                )
                region = MarkRegion(
                    bbox=bbox,
                    confidence=conf,
                    region_type="number",
                )
                regions.append(region)
        return regions

    def _detect_with_cv(self, image: np.ndarray) -> list[MarkRegion]:
        number_regions = self.drawing_parser.extract_number_regions(image)
        leader_lines = self.drawing_parser.detect_leader_lines(image)
        regions = number_regions + leader_lines
        regions = self._associate_numbers_with_lines(regions)
        return regions

    def _merge_yolo_and_cv_results(
        self,
        yolo_regions: list[MarkRegion],
        cv_regions: list[MarkRegion],
    ) -> list[MarkRegion]:
        if not yolo_regions:
            return cv_regions
        if not cv_regions:
            return yolo_regions

        yolo_numbers = [r for r in yolo_regions if r.region_type == "number"]
        cv_numbers = [r for r in cv_regions if r.region_type == "number"]
        cv_lines = [r for r in cv_regions if r.region_type == "leader_line"]

        merged_numbers = self._merge_number_regions(yolo_numbers, cv_numbers)
        result = merged_numbers + cv_lines
        return result

    def _merge_number_regions(
        self,
        yolo_numbers: list[MarkRegion],
        cv_numbers: list[MarkRegion],
    ) -> list[MarkRegion]:
        if not yolo_numbers:
            return cv_numbers
        if not cv_numbers:
            return yolo_numbers

        merged: list[MarkRegion] = list(yolo_numbers)
        used_cv: set[int] = set()

        for cv_num in cv_numbers:
            is_duplicate = False
            for yolo_num in yolo_numbers:
                iou = self._compute_region_iou(cv_num.bbox, yolo_num.bbox)
                center_dist = np.sqrt(
                    (cv_num.bbox.center[0] - yolo_num.bbox.center[0]) ** 2 +
                    (cv_num.bbox.center[1] - yolo_num.bbox.center[1]) ** 2
                )
                if iou > 0.3 or center_dist < 20:
                    is_duplicate = True
                    break
            if not is_duplicate:
                merged.append(cv_num)

        return merged

    def _associate_numbers_with_lines(
        self, regions: list[MarkRegion]
    ) -> list[MarkRegion]:
        numbers = [r for r in regions if r.region_type == "number"]
        lines = [r for r in regions if r.region_type == "leader_line"]
        if not numbers or not lines:
            return regions
        for number in numbers:
            num_cx, num_cy = number.bbox.center
            best_line = None
            best_dist = float("inf")
            for line in lines:
                line_cx, line_cy = line.bbox.center
                dist = np.sqrt((num_cx - line_cx) ** 2 + (num_cy - line_cy) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_line = line
        return regions

    def filter_small_regions(
        self, regions: list[MarkRegion], min_area: int = 50
    ) -> list[MarkRegion]:
        return [r for r in regions if r.bbox.area >= min_area]

    def merge_overlapping_regions(
        self, regions: list[MarkRegion], iou_threshold: float = 0.5
    ) -> list[MarkRegion]:
        if not regions:
            return regions
        boxes = np.array([[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2] for r in regions])
        scores = np.array([r.confidence for r in regions])
        indices = self._nms(boxes, scores, iou_threshold)
        return [regions[i] for i in indices]

    @staticmethod
    def _compute_region_iou(box1: BoundingBox, box2: BoundingBox) -> float:
        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = box1.area
        area2 = box2.area
        if area1 + area2 - inter <= 0:
            return 0.0
        return inter / (area1 + area2 - inter)

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        return keep
