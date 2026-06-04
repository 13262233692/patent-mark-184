from __future__ import annotations

import cv2
import numpy as np
from loguru import logger

from app.config import settings
from app.models.schemas import BoundingBox, DrawingParseResult, MarkRegion


class DrawingParser:
    def __init__(self):
        self.min_area = settings.MARK_MIN_AREA
        self.max_area = settings.MARK_MAX_AREA

    def parse(self, image: np.ndarray) -> DrawingParseResult:
        h, w = image.shape[:2]
        result = DrawingParseResult(
            image_width=w,
            image_height=h,
        )
        return result

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = self._to_gray(image)
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        return cleaned

    def extract_number_regions(self, image: np.ndarray) -> list[MarkRegion]:
        binary = self.preprocess(image)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        regions: list[MarkRegion] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 0.2 or aspect_ratio > 5.0:
                continue
            bbox = BoundingBox(x1=float(x), y1=float(y),
                               x2=float(x + w), y2=float(y + h))
            regions.append(MarkRegion(
                bbox=bbox,
                confidence=min(area / self.min_area, 1.0),
                region_type="number",
            ))
        regions.sort(key=lambda r: (r.bbox.y1, r.bbox.x1))
        return regions

    def detect_leader_lines(self, image: np.ndarray) -> list[MarkRegion]:
        solid_lines = self._detect_solid_lines(image)
        dashed_lines = self._detect_dashed_lines_morphological(image)
        dotted_lines = self._detect_dotted_lines(image)
        dash_dot_lines = self._detect_dash_dot_lines(image)
        gap_tolerant_lines = self._detect_gap_tolerant_lines(image)

        all_lines = solid_lines + dashed_lines + dotted_lines + dash_dot_lines + gap_tolerant_lines
        merged = self._merge_duplicate_lines(all_lines)
        classified = self._classify_line_styles(image, merged)
        return classified

    def _detect_solid_lines(self, image: np.ndarray) -> list[MarkRegion]:
        gray = self._to_gray(image)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=80,
            minLineLength=30,
            maxLineGap=10
        )
        return self._hough_results_to_regions(lines)

    def _detect_dashed_lines_morphological(self, image: np.ndarray) -> list[MarkRegion]:
        gray = self._to_gray(image)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
        d_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))

        h_closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, h_kernel, iterations=2)
        v_closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, v_kernel, iterations=2)
        d_closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, d_kernel, iterations=3)

        combined = cv2.bitwise_or(h_closed, v_closed)
        combined = cv2.bitwise_or(combined, d_closed)

        thin = cv2.ximgproc.thinning(combined) if hasattr(cv2, 'ximgproc') else combined
        edges = cv2.Canny(combined, 50, 150, apertureSize=3)
        edges = cv2.bitwise_or(edges, thin if thin.ndim == 2 else combined)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=50,
            minLineLength=40,
            maxLineGap=25
        )
        return self._hough_results_to_regions(lines)

    def _detect_dotted_lines(self, image: np.ndarray) -> list[MarkRegion]:
        gray = self._to_gray(image)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        dot_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(binary, dot_kernel, iterations=2)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 3))
        bridged = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, close_kernel, iterations=2)

        edges = cv2.Canny(bridged, 30, 100, apertureSize=3)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=40,
            minLineLength=30,
            maxLineGap=35
        )
        return self._hough_results_to_regions(lines)

    def _detect_dash_dot_lines(self, image: np.ndarray) -> list[MarkRegion]:
        gray = self._to_gray(image)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        short_dash_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
        step1 = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, short_dash_kernel, iterations=1)

        long_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        step2 = cv2.morphologyEx(step1, cv2.MORPH_CLOSE, long_close_kernel, iterations=2)

        edges = cv2.Canny(step2, 40, 120, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=45,
            minLineLength=35,
            maxLineGap=30
        )
        return self._hough_results_to_regions(lines)

    def _detect_gap_tolerant_lines(self, image: np.ndarray) -> list[MarkRegion]:
        gray = self._to_gray(image)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        short_lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=25,
            minLineLength=10,
            maxLineGap=5
        )
        if short_lines is None:
            return []

        segments_by_angle: dict[int, list[tuple[float, float, float, float]]] = {}
        for line in short_lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if length < 8:
                continue
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if angle < 0:
                angle += 180
            bucket = int(angle / 5) * 5
            if bucket not in segments_by_angle:
                segments_by_angle[bucket] = []
            segments_by_angle[bucket].append((float(x1), float(y1), float(x2), float(y2)))

        grouped_lines = self._group_collinear_segments(segments_by_angle)
        return self._grouped_to_regions(grouped_lines)

    def _group_collinear_segments(
        self,
        segments_by_angle: dict[int, list[tuple[float, float, float, float]]],
    ) -> list[tuple[float, float, float, float]]:
        result: list[tuple[float, float, float, float]] = []
        for bucket, segments in segments_by_angle.items():
            if len(segments) < 2:
                continue
            used: set[int] = set()
            for i in range(len(segments)):
                if i in used:
                    continue
                group = [segments[i]]
                used.add(i)
                for j in range(i + 1, len(segments)):
                    if j in used:
                        continue
                    if self._are_collinear_and_close(segments[i], segments[j], bucket):
                        group.append(segments[j])
                        used.add(j)
                if len(group) >= 2:
                    merged = self._merge_segment_group(group)
                    line_len = np.sqrt((merged[2] - merged[0]) ** 2 + (merged[3] - merged[1]) ** 2)
                    if line_len >= 20:
                        result.append(merged)
        return result

    @staticmethod
    def _are_collinear_and_close(
        seg1: tuple[float, float, float, float],
        seg2: tuple[float, float, float, float],
        angle_bucket: int,
    ) -> bool:
        angle_rad = np.radians(angle_bucket)
        dx = np.cos(angle_rad)
        dy = np.sin(angle_rad)
        perp_dx = -dy
        perp_dy = dx

        def perp_dist(px, py, x1, y1):
            return abs((px - x1) * perp_dx + (py - y1) * perp_dy)

        max_perp = 15.0
        d1 = min(perp_dist(seg2[0], seg2[1], seg1[0], seg1[1]),
                 perp_dist(seg2[2], seg2[3], seg1[0], seg1[1]))
        d2 = min(perp_dist(seg1[0], seg1[1], seg2[0], seg2[1]),
                 perp_dist(seg1[2], seg1[3], seg2[0], seg2[1]))
        if d1 > max_perp or d2 > max_perp:
            return False

        proj1_start = seg1[0] * dx + seg1[1] * dy
        proj1_end = seg1[2] * dx + seg1[3] * dy
        proj2_start = seg2[0] * dx + seg2[1] * dy
        proj2_end = seg2[2] * dx + seg2[3] * dy

        p1_min, p1_max = min(proj1_start, proj1_end), max(proj1_start, proj1_end)
        p2_min, p2_max = min(proj2_start, proj2_end), max(proj2_start, proj2_end)

        gap = max(0, p2_min - p1_max) if p2_min > p1_max else max(0, p1_min - p2_max)
        span = max(p1_max, p2_max) - min(p1_min, p2_min)
        if span == 0:
            return False

        gap_ratio = gap / span
        return gap_ratio < 0.6

    @staticmethod
    def _merge_segment_group(
        group: list[tuple[float, float, float, float]],
    ) -> tuple[float, float, float, float]:
        xs = [s[0] for s in group] + [s[2] for s in group]
        ys = [s[1] for s in group] + [s[3] for s in group]

        cx = np.mean(xs)
        cy = np.mean(ys)

        dx_vals = [s[2] - s[0] for s in group]
        dy_vals = [s[3] - s[1] for s in group]
        avg_dx = np.mean(dx_vals)
        avg_dy = np.mean(dy_vals)
        length = np.sqrt(avg_dx ** 2 + avg_dy ** 2)
        if length < 1e-6:
            return (float(cx), float(cy), float(cx), float(cy))
        ux = avg_dx / length
        uy = avg_dy / length

        projections = [(x - cx) * ux + (y - cy) * uy for x, y in zip(xs, ys)]
        t_min = min(projections)
        t_max = max(projections)

        x1 = cx + t_min * ux
        y1 = cy + t_min * uy
        x2 = cx + t_max * ux
        y2 = cy + t_max * uy
        return (float(x1), float(y1), float(x2), float(y2))

    def _grouped_to_regions(
        self, grouped: list[tuple[float, float, float, float]]
    ) -> list[MarkRegion]:
        regions: list[MarkRegion] = []
        for x1, y1, x2, y2 in grouped:
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if length < 20:
                continue
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
            if not (5 < angle < 88):
                continue
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)
            bbox = BoundingBox(x1=x_min, y1=y_min, x2=x_max, y2=y_max)
            regions.append(MarkRegion(
                bbox=bbox,
                confidence=min(length / 100.0, 1.0),
                region_type="leader_line",
            ))
        return regions

    def _hough_results_to_regions(
        self, lines, min_length: float = 20, angle_range: tuple = (5, 88)
    ) -> list[MarkRegion]:
        regions: list[MarkRegion] = []
        if lines is None:
            return regions
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if length < min_length:
                continue
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
            if not (angle_range[0] < angle < angle_range[1]):
                continue
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)
            bbox = BoundingBox(
                x1=float(x_min), y1=float(y_min),
                x2=float(x_max), y2=float(y_max)
            )
            regions.append(MarkRegion(
                bbox=bbox,
                confidence=min(length / 100.0, 1.0),
                region_type="leader_line",
            ))
        return regions

    def _merge_duplicate_lines(
        self, lines: list[MarkRegion], distance_threshold: float = 20.0
    ) -> list[MarkRegion]:
        if not lines:
            return lines
        merged: list[MarkRegion] = []
        used: set[int] = set()
        for i in range(len(lines)):
            if i in used:
                continue
            group = [lines[i]]
            ci = lines[i].bbox.center
            for j in range(i + 1, len(lines)):
                if j in used:
                    continue
                cj = lines[j].bbox.center
                dist = np.sqrt((ci[0] - cj[0]) ** 2 + (ci[1] - cj[1]) ** 2)
                iou = self._compute_iou(lines[i].bbox, lines[j].bbox)
                if dist < distance_threshold or iou > 0.3:
                    group.append(lines[j])
                    used.add(j)
            used.add(i)
            best = max(group, key=lambda r: r.confidence)
            if len(group) > 1:
                x1 = min(r.bbox.x1 for r in group)
                y1 = min(r.bbox.y1 for r in group)
                x2 = max(r.bbox.x2 for r in group)
                y2 = max(r.bbox.y2 for r in group)
                merged.append(MarkRegion(
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=best.confidence,
                    region_type="leader_line",
                    line_style=best.line_style,
                    line_confidence=best.line_confidence,
                    dash_ratio=best.dash_ratio,
                ))
            else:
                merged.append(best)
        return merged

    @staticmethod
    def _compute_iou(box1: BoundingBox, box2: BoundingBox) -> float:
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

    def _classify_line_styles(
        self, image: np.ndarray, lines: list[MarkRegion]
    ) -> list[MarkRegion]:
        gray = self._to_gray(image)
        h, w = gray.shape[:2]
        classified: list[MarkRegion] = []

        for line in lines:
            if line.region_type != "leader_line":
                classified.append(line)
                continue

            line_style, line_conf, dash_ratio = self._analyze_line_pixels(
                gray, line.bbox
            )
            classified.append(MarkRegion(
                bbox=line.bbox,
                confidence=line.confidence,
                region_type=line.region_type,
                line_style=line_style,
                line_confidence=line_conf,
                dash_ratio=dash_ratio,
            ))

        return classified

    def _analyze_line_pixels(
        self, gray: np.ndarray, bbox: BoundingBox
    ) -> tuple[str, float, float]:
        x1 = max(0, int(bbox.x1) - 3)
        y1 = max(0, int(bbox.y1) - 3)
        x2 = min(gray.shape[1], int(bbox.x2) + 3)
        y2 = min(gray.shape[0], int(bbox.y2) + 3)
        roi = gray[y1:y2, x1:x2]

        if roi.size == 0:
            return "solid", 0.5, 0.0

        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        line_len = np.sqrt((bbox.x2 - bbox.x1) ** 2 + (bbox.y2 - bbox.y1) ** 2)
        if line_len < 5:
            return "solid", 0.3, 0.0

        num_samples = max(int(line_len), 20)
        t_values = np.linspace(0, 1, num_samples)

        sx, sy = bbox.x1 - x1, bbox.y1 - y1
        ex, ey = bbox.x2 - x1, bbox.y2 - y1

        sample_x = (sx + t_values * (ex - sx)).astype(int)
        sample_y = (sy + t_values * (ey - sy)).astype(int)

        valid = (
            (sample_x >= 0) & (sample_x < roi.shape[1]) &
            (sample_y >= 0) & (sample_y < roi.shape[0])
        )
        sample_x = sample_x[valid]
        sample_y = sample_y[valid]

        if len(sample_x) < 10:
            return "solid", 0.3, 0.0

        pixel_values = binary[sample_y, sample_x]
        fill_count = np.sum(pixel_values > 0)
        total_count = len(pixel_values)
        fill_ratio = fill_count / total_count if total_count > 0 else 1.0

        transitions = 0
        for i in range(1, len(pixel_values)):
            if (pixel_values[i] > 0) != (pixel_values[i - 1] > 0):
                transitions += 1
        transition_rate = transitions / total_count if total_count > 0 else 0

        run_lengths: list[int] = []
        current_run = 0
        for v in pixel_values:
            if v > 0:
                current_run += 1
            else:
                if current_run > 0:
                    run_lengths.append(current_run)
                    current_run = 0
        if current_run > 0:
            run_lengths.append(current_run)

        gap_lengths: list[int] = []
        current_gap = 0
        in_gap = pixel_values[0] == 0
        for v in pixel_values:
            if v == 0:
                current_gap += 1
            else:
                if in_gap and current_gap > 0:
                    gap_lengths.append(current_gap)
                current_gap = 0
                in_gap = False
            if v == 0:
                in_gap = True

        return self._classify_from_features(
            fill_ratio, transition_rate, run_lengths, gap_lengths
        )

    @staticmethod
    def _classify_from_features(
        fill_ratio: float,
        transition_rate: float,
        run_lengths: list[int],
        gap_lengths: list[int],
    ) -> tuple[str, float, float]:
        dash_ratio = 1.0 - fill_ratio

        if fill_ratio > 0.85:
            return "solid", 0.9, dash_ratio

        if fill_ratio > 0.7:
            if transition_rate > 0.2:
                return "dashed", 0.7, dash_ratio
            return "solid", 0.6, dash_ratio

        if not run_lengths:
            return "dotted", 0.5, dash_ratio

        avg_run = np.mean(run_lengths) if run_lengths else 0
        avg_gap = np.mean(gap_lengths) if gap_lengths else 0

        if avg_run <= 3 and transition_rate > 0.3:
            return "dotted", 0.85, dash_ratio

        if len(run_lengths) >= 2:
            long_runs = [r for r in run_lengths if r > avg_run * 1.5] if avg_run > 0 else []
            short_runs = [r for r in run_lengths if r <= max(avg_run * 0.5, 3)] if avg_run > 0 else run_lengths
            if long_runs and short_runs:
                return "dash_dot", 0.8, dash_ratio

        if avg_run > 5 and transition_rate > 0.15:
            return "dashed", 0.85, dash_ratio

        if avg_run <= 5 and transition_rate > 0.25:
            return "dotted", 0.75, dash_ratio

        return "dashed", 0.5, dash_ratio

    def extract_cropped_region(self, image: np.ndarray, bbox: BoundingBox,
                               padding: int = 5) -> np.ndarray:
        h, w = image.shape[:2]
        x1 = max(0, int(bbox.x1) - padding)
        y1 = max(0, int(bbox.y1) - padding)
        x2 = min(w, int(bbox.x2) + padding)
        y2 = min(h, int(bbox.y2) + padding)
        return image[y1:y2, x1:x2]

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
