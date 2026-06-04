from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings
from app.models.schemas import BoundingBox, MarkRegion, OCRResult
from app.services.drawing_parser import DrawingParser


class OCRRecognizer:
    def __init__(self):
        self.use_paddle = settings.OCR_USE_PADDLE
        self.paddle_ocr = None
        self.drawing_parser = DrawingParser()
        self._initialized = False

    def initialize(self) -> bool:
        if self._initialized:
            return True
        try:
            if self.use_paddle:
                return self._init_paddle()
            return self._init_cv()
        except Exception as e:
            logger.warning(f"OCR initialization failed: {e}, falling back to CV-based OCR")
            return self._init_cv()

    def _init_paddle(self) -> bool:
        try:
            from paddleocr import PaddleOCR
            self.paddle_ocr = PaddleOCR(
                use_angle_cls=settings.OCR_USE_ANGLE_CLS,
                lang=settings.OCR_LANG,
                show_log=False,
            )
            self._initialized = True
            logger.info("PaddleOCR initialized successfully")
            return True
        except Exception as e:
            logger.warning(f"PaddleOCR init failed: {e}")
            return self._init_cv()

    def _init_cv(self) -> bool:
        self.use_paddle = False
        self._initialized = True
        logger.info("Using CV-based digit recognition")
        return True

    def recognize(self, image: np.ndarray, regions: list[MarkRegion]) -> list[OCRResult]:
        if not self._initialized:
            self.initialize()
        number_regions = [r for r in regions if r.region_type == "number"]
        if not number_regions:
            return []
        if self.use_paddle and self.paddle_ocr is not None:
            return self._recognize_with_paddle(image, number_regions)
        return self._recognize_with_cv(image, number_regions)

    def _recognize_with_paddle(
        self, image: np.ndarray, regions: list[MarkRegion]
    ) -> list[OCRResult]:
        results: list[OCRResult] = []
        for region in regions:
            cropped = self.drawing_parser.extract_cropped_region(image, region.bbox)
            if cropped.size == 0:
                continue
            try:
                ocr_output = self.paddle_ocr.ocr(cropped, cls=True)
                if ocr_output and ocr_output[0]:
                    best_text = ""
                    best_conf = 0.0
                    for line in ocr_output[0]:
                        text = line[1][0]
                        conf = line[1][1]
                        digit_text = self._extract_digits(text)
                        if digit_text and conf > best_conf:
                            best_text = digit_text
                            best_conf = conf
                    if best_text:
                        results.append(OCRResult(
                            mark_number=best_text,
                            confidence=best_conf,
                            bbox=region.bbox,
                            text=line[1][0] if ocr_output[0] else "",
                        ))
            except Exception as e:
                logger.warning(f"PaddleOCR recognition failed for region: {e}")
        return results

    def _recognize_with_cv(
        self, image: np.ndarray, regions: list[MarkRegion]
    ) -> list[OCRResult]:
        results: list[OCRResult] = []
        full_text_results = self._ocr_full_image(image)
        for region in regions:
            region_cx, region_cy = region.bbox.center
            best_match: Optional[OCRResult] = None
            best_dist = float("inf")
            for text_result in full_text_results:
                text_bbox = text_result.bbox
                text_cx, text_cy = text_bbox.center
                dist = np.sqrt((region_cx - text_cx) ** 2 + (region_cy - text_cy) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_match = text_result
            if best_match and best_dist < max(region.bbox.width, region.bbox.height) * 2:
                results.append(best_match)
        return results

    def _ocr_full_image(self, image: np.ndarray) -> list[OCRResult]:
        gray = self.drawing_parser._to_gray(image)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        results: list[OCRResult] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 30 or area > 8000:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / h if h > 0 else 0
            if aspect < 0.2 or aspect > 4.0:
                continue
            roi = binary[y:y + h, x:x + w]
            digit_text = self._template_match_digit(roi)
            if digit_text:
                bbox = BoundingBox(x1=float(x), y1=float(y),
                                   x2=float(x + w), y2=float(y + h))
                results.append(OCRResult(
                    mark_number=digit_text,
                    confidence=0.6,
                    bbox=bbox,
                    text=digit_text,
                ))
        return results

    def _template_match_digit(self, roi: np.ndarray) -> str:
        resized = cv2.resize(roi, (20, 30))
        total_pixels = resized.shape[0] * resized.shape[1]
        white_pixels = cv2.countNonZero(resized)
        fill_ratio = white_pixels / total_pixels if total_pixels > 0 else 0
        if fill_ratio < 0.05 or fill_ratio > 0.95:
            return ""
        h, w = resized.shape
        top_fill = cv2.countNonZero(resized[:h // 3, :]) / (w * (h // 3)) if h > 0 else 0
        mid_fill = cv2.countNonZero(resized[h // 3:2 * h // 3, :]) / (w * (h // 3)) if h > 0 else 0
        bot_fill = cv2.countNonZero(resized[2 * h // 3:, :]) / (w * (h // 3)) if h > 0 else 0
        left_fill = cv2.countNonZero(resized[:, :w // 3]) / ((w // 3) * h) if w > 0 else 0
        right_fill = cv2.countNonZero(resized[:, 2 * w // 3:]) / ((w // 3) * h) if w > 0 else 0
        center_fill = cv2.countNonZero(resized[h // 4:3 * h // 4, w // 4:3 * w // 4]) / (
                (w // 2) * (h // 2)) if w > 0 and h > 0 else 0
        features = [fill_ratio, top_fill, mid_fill, bot_fill, left_fill, right_fill, center_fill]
        digit = self._classify_digit(features)
        return digit

    @staticmethod
    def _classify_digit(features: list[float]) -> str:
        fill, top, mid, bot, left, right, center = features
        digit_profiles = {
            "0": (0.35, 0.35, 0.20, 0.35, 0.30, 0.30, 0.05),
            "1": (0.15, 0.20, 0.15, 0.20, 0.10, 0.10, 0.10),
            "2": (0.35, 0.40, 0.35, 0.40, 0.15, 0.35, 0.25),
            "3": (0.30, 0.35, 0.30, 0.35, 0.10, 0.30, 0.20),
            "4": (0.30, 0.25, 0.35, 0.15, 0.25, 0.25, 0.15),
            "5": (0.35, 0.40, 0.35, 0.35, 0.30, 0.15, 0.20),
            "6": (0.40, 0.35, 0.30, 0.40, 0.35, 0.25, 0.15),
            "7": (0.25, 0.35, 0.15, 0.15, 0.10, 0.25, 0.10),
            "8": (0.40, 0.35, 0.35, 0.35, 0.30, 0.30, 0.15),
            "9": (0.35, 0.35, 0.35, 0.30, 0.20, 0.35, 0.15),
        }
        best_digit = ""
        best_score = float("inf")
        for digit, profile in digit_profiles.items():
            score = sum((f - p) ** 2 for f, p in zip(features, profile))
            if score < best_score:
                best_score = score
                best_digit = digit
        threshold = 0.15
        if best_score > threshold:
            return ""
        return best_digit

    @staticmethod
    def _extract_digits(text: str) -> str:
        digits = re.findall(r'\d+', text)
        return ''.join(digits) if digits else ""
