from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional

from loguru import logger

from app.config import settings
from app.models.schemas import (
    AssociationResult,
    BoundingBox,
    MarkDescription,
    MarkRegion,
    OCRResult,
)


class TextAssociator:
    def __init__(self):
        self.spec_pattern = re.compile(
            r'(?<![0-9])(\d{1,4})\s*[：:－\-–—.．]\s*([^0-9\n]+?)(?=(?<![0-9])\d{1,4}\s*[：:－\-–—.．]|$)',
            re.DOTALL,
        )
        self.bracket_pattern = re.compile(
            r'[（(]\s*(\d{1,4})\s*[）)]\s*[：:－\-–—]?\s*([^0-9(（\n]+?)(?=[（(]\s*\d{1,4}|$)',
            re.DOTALL,
        )
        self.simple_pattern = re.compile(
            r'(?<![0-9])(\d{1,4})\s*[为是]\s*([^0-9\n，。；;]+)',
        )

    def parse_specification(self, text: str) -> list[MarkDescription]:
        descriptions: list[MarkDescription] = []
        seen_numbers: set[str] = set()

        for pattern in [self.spec_pattern, self.bracket_pattern, self.simple_pattern]:
            matches = pattern.findall(text)
            for match in matches:
                number = match[0].strip()
                desc = match[1].strip()
                if not number or not desc:
                    continue
                if number in seen_numbers:
                    continue
                if len(desc) < 1 or len(desc) > 200:
                    continue
                seen_numbers.add(number)
                descriptions.append(MarkDescription(
                    mark_number=number,
                    description=desc,
                    source_text=f"{number}-{desc}",
                ))
        return descriptions

    def associate(
        self,
        ocr_results: list[OCRResult],
        detected_marks: list[MarkRegion],
        specification_text: str,
    ) -> list[AssociationResult]:
        mark_descriptions = self.parse_specification(specification_text)
        desc_map: dict[str, MarkDescription] = {
            d.mark_number: d for d in mark_descriptions
        }
        results: list[AssociationResult] = []
        leader_lines = [m for m in detected_marks if m.region_type == "leader_line"]

        for ocr_result in ocr_results:
            number = ocr_result.mark_number
            description = desc_map.get(number)
            desc_text = description.description if description else ""
            source = description.source_text if description else ""

            if not desc_text:
                desc_text = self._fuzzy_match_description(number, mark_descriptions)

            nearby_leaders, nearby_styles = self._find_nearby_leader_lines(
                ocr_result.bbox, leader_lines
            )

            results.append(AssociationResult(
                mark_number=number,
                description=desc_text,
                ocr_confidence=ocr_result.confidence,
                detection_confidence=self._get_detection_confidence(
                    ocr_result.bbox, detected_marks
                ),
                bbox=ocr_result.bbox,
                leader_lines=nearby_leaders,
                leader_line_styles=nearby_styles,
            ))

        for desc in mark_descriptions:
            if desc.mark_number not in {r.mark_number for r in results}:
                results.append(AssociationResult(
                    mark_number=desc.mark_number,
                    description=desc.description,
                    ocr_confidence=0.0,
                    detection_confidence=0.0,
                    bbox=BoundingBox(x1=0, y1=0, x2=0, y2=0),
                    leader_lines=[],
                ))

        results.sort(key=lambda r: self._natural_sort_key(r.mark_number))
        return results

    def build_mark_list(self, associations: list[AssociationResult]) -> list[str]:
        return [a.mark_number for a in associations]

    @staticmethod
    def _fuzzy_match_description(
        number: str, descriptions: list[MarkDescription]
    ) -> str:
        for desc in descriptions:
            if SequenceMatcher(None, number, desc.mark_number).ratio() > 0.8:
                return desc.description
        return ""

    @staticmethod
    def _find_nearby_leader_lines(
        bbox: BoundingBox, leader_lines: list[MarkRegion]
    ) -> tuple[list[BoundingBox], list[str]]:
        cx, cy = bbox.center
        max_dist = max(bbox.width, bbox.height) * 4
        nearby: list[BoundingBox] = []
        styles: list[str] = []
        for line in leader_lines:
            lx, ly = line.bbox.center
            dist = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
            if dist < max_dist:
                nearby.append(line.bbox)
                styles.append(line.line_style)
        return nearby, styles

    @staticmethod
    def _get_detection_confidence(
        bbox: BoundingBox, detected_marks: list[MarkRegion]
    ) -> float:
        for mark in detected_marks:
            if (abs(mark.bbox.x1 - bbox.x1) < 5 and
                    abs(mark.bbox.y1 - bbox.y1) < 5 and
                    abs(mark.bbox.x2 - bbox.x2) < 5 and
                    abs(mark.bbox.y2 - bbox.y2) < 5):
                return mark.confidence
        return 0.0

    @staticmethod
    def _natural_sort_key(s: str) -> list:
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', s)
        ]
