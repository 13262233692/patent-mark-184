from __future__ import annotations

import re
from collections import deque
from typing import Optional

import numpy as np
from loguru import logger

from app.models.schemas import (
    AssociationResult,
    AssemblyTree,
    ConnectionEdge,
    MarkRegion,
    PartNode,
)


class RelationshipBuilder:
    def __init__(self):
        self.container_keywords = {
            "壳体", "外壳", "箱体", "底座", "基座", "主体", "支架",
            "框架", "机架", "安装座", "容纳件", "外壳体", "外罩",
            "机壳", "盒体", "盘体", "筒体", "管道", "腔体",
            "housing", "case", "body", "base", "frame", "shell",
            "container", "chassis", "enclosure",
        }
        self.fastener_keywords = {
            "螺栓", "螺钉", "螺丝", "螺母", "垫圈", "铆钉", "销钉",
            "销", "卡扣", "紧固件", "连接件", "卡簧", "挡圈",
            "bolt", "screw", "nut", "washer", "rivet", "pin",
            "fastener", "clip",
        }
        self.subassembly_keywords = {
            "组件", "部件", "模块", "总成", "子装配", "单元",
            "assembly", "module", "unit", "subassembly",
        }

    def build_assembly_tree(
        self,
        associations: list[AssociationResult],
        detected_marks: list[MarkRegion],
        root_part: Optional[str] = None,
    ) -> AssemblyTree:
        if not associations:
            return AssemblyTree(root_part="", nodes=[], edges=[], depth=0, total_parts=0)

        if root_part is None:
            root_part = self._infer_root_part(associations)

        part_map: dict[str, AssociationResult] = {
            a.mark_number: a for a in associations
        }

        positions = self._extract_part_positions(associations, detected_marks)
        part_types = self._classify_part_types(associations)
        adjacency = self._build_adjacency(associations, detected_marks)

        nodes: list[PartNode] = []
        edges: list[ConnectionEdge] = []
        visited: set[str] = set()
        max_depth = 0

        queue: deque[tuple[str, int, Optional[str]]] = deque()
        if root_part in part_map:
            queue.append((root_part, 0, None))

        while queue:
            current, level, parent = queue.popleft()
            if current in visited:
                continue
            visited.add(current)

            assoc = part_map.get(current)
            if not assoc:
                continue

            max_depth = max(max_depth, level)

            children = adjacency.get(current, [])
            unvisited_children = [c for c in children if c not in visited]

            node = PartNode(
                mark_number=current,
                description=assoc.description,
                level=level,
                parent=parent,
                children=unvisited_children,
                position=positions.get(current, (0.0, 0.0)),
                part_type=part_types.get(current, "part"),
                bounding_box=assoc.bbox if assoc.bbox and assoc.bbox.area > 0 else None,
            )
            nodes.append(node)

            for child in unvisited_children:
                edges.append(ConnectionEdge(
                    source=current,
                    target=child,
                    connection_type=self._infer_connection_type(
                        current, child, part_types
                    ),
                    confidence=0.8,
                ))
                queue.append((child, level + 1, current))

        for mark_number in part_map:
            if mark_number not in visited:
                assoc = part_map[mark_number]
                node = PartNode(
                    mark_number=mark_number,
                    description=assoc.description,
                    level=0,
                    parent=None,
                    children=[],
                    position=positions.get(mark_number, (0.0, 0.0)),
                    part_type=part_types.get(mark_number, "part"),
                    bounding_box=assoc.bbox if assoc.bbox and assoc.bbox.area > 0 else None,
                )
                nodes.append(node)

        return AssemblyTree(
            root_part=root_part,
            nodes=nodes,
            edges=edges,
            depth=max_depth,
            total_parts=len(nodes),
        )

    def _infer_root_part(
        self, associations: list[AssociationResult]
    ) -> str:
        if not associations:
            return ""

        scored: list[tuple[int, str]] = []
        for assoc in associations:
            score = 0
            desc = assoc.description
            desc_lower = desc.lower()

            for kw in self.container_keywords:
                if kw in desc or kw.lower() in desc_lower:
                    score += 10

            for kw in self.subassembly_keywords:
                if kw in desc or kw.lower() in desc_lower:
                    score += 5

            for kw in self.fastener_keywords:
                if kw in desc or kw.lower() in desc_lower:
                    score -= 15

            if assoc.bbox and assoc.bbox.area > 0:
                area_score = min(int(assoc.bbox.area / 1000), 5)
                score += area_score

            try:
                num = int(re.findall(r'\d+', assoc.mark_number)[0])
                if num <= 10:
                    score += 3
            except (IndexError, ValueError):
                pass

            scored.append((score, assoc.mark_number))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[0][1] if scored else associations[0].mark_number

    @staticmethod
    def _extract_part_positions(
        associations: list[AssociationResult],
        detected_marks: list[MarkRegion],
    ) -> dict[str, tuple[float, float]]:
        positions: dict[str, tuple[float, float]] = {}

        mark_positions: dict[str, tuple[float, float]] = {}
        for mark in detected_marks:
            if mark.region_type == "leader_line":
                continue
            cx, cy = mark.bbox.center
            for assoc in associations:
                bbox = assoc.bbox
                if bbox and bbox.area > 0:
                    d = np.sqrt(
                        (cx - bbox.center[0]) ** 2 +
                        (cy - bbox.center[1]) ** 2
                    )
                    if d < max(bbox.width, bbox.height) * 2:
                        mark_positions[assoc.mark_number] = (cx, cy)
                        break

        for assoc in associations:
            if assoc.mark_number in mark_positions:
                positions[assoc.mark_number] = mark_positions[assoc.mark_number]
            elif assoc.bbox and assoc.bbox.area > 0:
                positions[assoc.mark_number] = assoc.bbox.center

        return positions

    def _classify_part_types(
        self, associations: list[AssociationResult]
    ) -> dict[str, str]:
        result: dict[str, str] = {}
        for assoc in associations:
            desc = assoc.description
            desc_lower = desc.lower()
            part_type = "part"

            for kw in self.fastener_keywords:
                if kw in desc or kw.lower() in desc_lower:
                    part_type = "fastener"
                    break

            if part_type == "part":
                for kw in self.container_keywords:
                    if kw in desc or kw.lower() in desc_lower:
                        part_type = "assembly"
                        break

            if part_type == "part":
                for kw in self.subassembly_keywords:
                    if kw in desc or kw.lower() in desc_lower:
                        part_type = "subassembly"
                        break

            result[assoc.mark_number] = part_type
        return result

    def _build_adjacency(
        self,
        associations: list[AssociationResult],
        detected_marks: list[MarkRegion],
    ) -> dict[str, list[str]]:
        adjacency: dict[str, list[str]] = {}
        if not associations:
            return adjacency

        part_types = self._classify_part_types(associations)
        positions = self._extract_part_positions(associations, detected_marks)

        assembly_parts = [
            a.mark_number for a in associations
            if part_types.get(a.mark_number) in ("assembly", "subassembly")
        ]
        regular_parts = [
            a.mark_number for a in associations
            if part_types.get(a.mark_number) not in ("assembly", "subassembly")
        ]

        for part_num, _ in [(p, positions.get(p)) for p in regular_parts]:
            pos = positions.get(part_num, (0, 0))
            if pos == (0, 0) or not assembly_parts:
                if assembly_parts:
                    parent = assembly_parts[0]
                else:
                    continue
            else:
                closest_assembly = self._find_closest_part(
                    part_num, pos, assembly_parts, positions
                )
                parent = closest_assembly

            if parent not in adjacency:
                adjacency[parent] = []
            if part_num != parent and part_num not in adjacency[parent]:
                adjacency[parent].append(part_num)

        fasteners = [
            a.mark_number for a in associations
            if part_types.get(a.mark_number) == "fastener"
        ]
        for fastener in fasteners:
            pos = positions.get(fastener, (0, 0))
            closest = self._find_closest_part(
                fastener, pos,
                [p for p in associations if p.mark_number != fastener and p.mark_number not in adjacency.get(fastener, [])],
                positions
            )
            if closest and closest not in adjacency:
                if closest not in adjacency:
                    adjacency[closest] = []
                if fastener not in adjacency[closest]:
                    adjacency[closest].append(fastener)

        subassemblies = [
            a.mark_number for a in associations
            if part_types.get(a.mark_number) == "subassembly"
        ]
        for sub in subassemblies:
            assemblies = [
                a for a in associations
                if part_types.get(a.mark_number) == "assembly" and a.mark_number != sub
            ]
            if assemblies:
                parent = assemblies[0].mark_number
                if parent not in adjacency:
                    adjacency[parent] = []
                if sub not in adjacency[parent]:
                    adjacency[parent].append(sub)

        for assoc in associations:
            num = assoc.mark_number
            if num not in adjacency:
                adjacency[num] = []

        return adjacency

    @staticmethod
    def _find_closest_part(
        source: str,
        source_pos: tuple[float, float],
        targets,
        positions: dict[str, tuple[float, float]],
    ) -> Optional[str]:
        if not targets:
            return None
        target_nums = [
            t.mark_number if hasattr(t, 'mark_number') else t
            for t in targets
        ]
        if source in target_nums:
            target_nums.remove(source)
        if not target_nums:
            return None

        best = None
        best_dist = float("inf")
        sx, sy = source_pos
        for target in target_nums:
            tx, ty = positions.get(target, (0, 0))
            if (tx, ty) == (0, 0):
                continue
            dist = np.sqrt((sx - tx) ** 2 + (sy - ty) ** 2)
            if dist < best_dist:
                best_dist = dist
                best = target
        return best

    def _infer_connection_type(
        self,
        source: str,
        target: str,
        part_types: dict[str, str],
    ) -> str:
        src_type = part_types.get(source, "part")
        tgt_type = part_types.get(target, "part")

        if src_type == "assembly" and tgt_type in ("subassembly", "part"):
            return "contain"
        if src_type == "subassembly" and tgt_type == "part":
            return "contain"
        if tgt_type == "fastener":
            return "fasten"
        if src_type == "part" and tgt_type == "part":
            return "attach"
        return "connect"

    def compute_exploded_positions(
        self,
        tree: AssemblyTree,
        spacing: float = 80.0,
        direction: tuple[float, float] = (0.7, 0.7),
    ) -> dict[str, tuple[float, float, float]]:
        positions: dict[str, tuple[float, float, float]] = {}

        dx, dy = direction
        norm = np.sqrt(dx ** 2 + dy ** 2)
        if norm > 0:
            dx /= norm
            dy /= norm

        for node in tree.nodes:
            cx, cy = node.position
            z = node.level * spacing
            ex = cx + dx * z
            ey = cy + dy * z
            positions[node.mark_number] = (ex, ey, z)

        return positions

    def tree_to_mermaid(self, tree: AssemblyTree) -> str:
        if not tree.nodes:
            return "graph TD\n"

        lines = ["graph TD"]
        node_styles: dict[str, str] = {}

        type_styles = {
            "assembly": ":::assembly",
            "subassembly": ":::subassembly",
            "fastener": ":::fastener",
            "part": ":::part",
        }

        for node in tree.nodes:
            label = f"{node.mark_number}-{node.description}"
            style = type_styles.get(node.part_type, "")
            lines.append(f'    {node.mark_number}["{label}"]{style}')

        for edge in tree.edges:
            arrow = "-->"
            if edge.connection_type == "fasten":
                arrow = "-.fasten.->"
            elif edge.connection_type == "contain":
                arrow = "--包含-->"
            elif edge.connection_type == "attach":
                arrow = "--连接-->"
            lines.append(f"    {edge.source}{arrow}{edge.target}")

        lines.append("")
        lines.append("    classDef assembly fill:#e1f5fe,stroke:#0288d1,stroke-width:2px")
        lines.append("    classDef subassembly fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px")
        lines.append("    classDef part fill:#e8f5e9,stroke:#388e3c,stroke-width:2px")
        lines.append("    classDef fastener fill:#fff3e0,stroke:#f57c00,stroke-width:2px")

        return "\n".join(lines)

    def tree_to_newick(self, tree: AssemblyTree) -> str:
        if not tree.nodes:
            return ";"

        children_map: dict[str, list[str]] = {}
        for edge in tree.edges:
            if edge.source not in children_map:
                children_map[edge.source] = []
            children_map[edge.source].append(edge.target)

        def build(node_id: str) -> str:
            children = children_map.get(node_id, [])
            if not children:
                return node_id
            child_strs = [build(c) for c in children]
            return f"({','.join(child_strs)}){node_id}"

        roots = [n.mark_number for n in tree.nodes if n.level == 0]
        if not roots:
            return ";"
        if len(roots) == 1:
            return f"{build(roots[0])};"
        return f"({','.join(build(r) for r in roots)});"
