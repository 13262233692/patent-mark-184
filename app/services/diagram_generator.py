from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Optional

import numpy as np

from app.models.schemas import (
    AssemblyTree,
    AssemblyTreeResponse,
    BoundingBox,
    ConnectionEdge,
    ExplodedViewResponse,
    PartNode,
)


class DiagramGenerator:
    def __init__(self):
        self.type_colors = {
            "assembly": "#e1f5fe",
            "subassembly": "#f3e5f5",
            "part": "#e8f5e9",
            "fastener": "#fff3e0",
        }
        self.type_stroke_colors = {
            "assembly": "#0288d1",
            "subassembly": "#7b1fa2",
            "part": "#388e3c",
            "fastener": "#f57c00",
        }

    def generate_exploded_view(
        self,
        tree: AssemblyTree,
        exploded_positions: dict[str, tuple[float, float, float]],
        image_width: int = 800,
        image_height: int = 600,
        padding: int = 50,
    ) -> ExplodedViewResponse:
        if not tree.nodes:
            return ExplodedViewResponse(
                task_id="",
                svg_content="",
                width=image_width,
                height=image_height,
                part_count=0,
            )

        all_positions = list(exploded_positions.values())
        if not all_positions:
            return ExplodedViewResponse(
                task_id="",
                svg_content="",
                width=image_width,
                height=image_height,
                part_count=0,
            )

        xs = [p[0] for p in all_positions]
        ys = [p[1] for p in all_positions]
        zs = [p[2] for p in all_positions]

        if len(xs) == 1:
            scale = 1.0
            offset_x = image_width / 2
            offset_y = image_height / 2
        else:
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            min_z, max_z = min(zs), max(zs)

            data_width = max_x - min_x
            data_height = max_y - min_y
            data_depth = max_z - min_z if max_z != min_z else 1

            content_w = image_width - 2 * padding
            content_h = image_height - 2 * padding

            scale_x = content_w / data_width if data_width > 0 else 1
            scale_y = content_h / data_height if data_height > 0 else 1
            scale = min(scale_x, scale_y, 1.5)

            offset_x = padding - min_x * scale
            offset_y = padding - min_y * scale

        def transform(x: float, y: float, z: float) -> tuple[float, float]:
            depth_offset = z * 0.1
            return (x * scale + offset_x + depth_offset, y * scale + offset_y + depth_offset)

        svg_parts: list[str] = []
        svg_leader_lines: list[str] = []
        svg_labels: list[str] = []
        svg_connections: list[str] = []
        bounding_boxes: dict[str, BoundingBox] = {}

        max_z = max(zs) if zs else 0

        sorted_nodes = sorted(tree.nodes, key=lambda n: exploded_positions.get(n.mark_number, (0, 0, 0))[2])

        for node in sorted_nodes:
            pos = exploded_positions.get(node.mark_number)
            if pos is None:
                continue
            tx, ty, tz = pos
            sx, sy = transform(tx, ty, tz)

            part_color = self.type_colors.get(node.part_type, "#e8f5e9")
            stroke_color = self.type_stroke_colors.get(node.part_type, "#388e3c")
            alpha = 0.5 + 0.5 * (1 - tz / (max_z + 1)) if max_z > 0 else 1.0

            box_w = max(80, min(160, 100 * (1 - tz / (max_z + 50))))
            box_h = max(40, min(80, 50 * (1 - tz / (max_z + 50))))

            svg_parts.append(
                f'  <rect x="{sx - box_w/2:.1f}" y="{sy - box_h/2:.1f}" '
                f'width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="8" ry="8" '
                f'fill="{part_color}" fill-opacity="{alpha:.2f}" '
                f'stroke="{stroke_color}" stroke-width="2" '
                f'data-mark="{node.mark_number}" '
                f'data-type="{node.part_type}"/>'
            )

            label_font = max(10, int(14 * (1 - tz / (max_z + 50))))
            svg_labels.append(
                f'  <text x="{sx:.1f}" y="{sy + 4:.1f}" '
                f'text-anchor="middle" font-family="Arial, sans-serif" '
                f'font-size="{label_font}" font-weight="bold" '
                f'fill="#333333">{node.mark_number}</text>'
            )

            if sy + 4 + box_h/2 + 15 < image_height - padding:
                svg_labels.append(
                    f'  <text x="{sx:.1f}" y="{sy + box_h/2 + 18:.1f}" '
                    f'text-anchor="middle" font-family="Arial, sans-serif" '
                    f'font-size="{max(9, label_font - 2)}" '
                    f'fill="#666666">{node.description[:12]}</text>'
                )

            leader_start_y = sy - box_h/2
            if node.position != (0, 0):
                ox, oy = node.position
                osx, osy = transform(ox, oy, 0)
                dash_pattern = "8,4" if tz > 0 else "none"
                svg_leader_lines.append(
                    f'  <line x1="{sx:.1f}" y1="{leader_start_y:.1f}" '
                    f'x2="{osx:.1f}" y2="{osy:.1f}" '
                    f'stroke="#999999" stroke-width="1" '
                    f'stroke-dasharray="{dash_pattern}" '
                    f'stroke-opacity="0.5"/>'
                )

            bounding_boxes[node.mark_number] = BoundingBox(
                x1=sx - box_w/2,
                y1=sy - box_h/2,
                x2=sx + box_w/2,
                y2=sy + box_h/2 + (30 if sy + box_h/2 + 15 < image_height - padding else 0),
            )

        for edge in tree.edges:
            src_pos = exploded_positions.get(edge.source)
            tgt_pos = exploded_positions.get(edge.target)
            if not src_pos or not tgt_pos:
                continue
            sx, sy, sz = src_pos
            tx, ty, tz = tgt_pos
            ssx, ssy = transform(sx, sy, sz)
            tsx, tsy = transform(tx, ty, tz)

            color = "#9e9e9e"
            width = 1
            dash = "4,2"
            if edge.connection_type == "contain":
                color = "#7e57c2"
                dash = "none"
                width = 2
            elif edge.connection_type == "fasten":
                color = "#ffa726"
                dash = "2,2"
            elif edge.connection_type == "attach":
                color = "#66bb6a"

            mid_x = (ssx + tsx) / 2
            mid_y = (ssy + tsy) / 2
            arrow = self._generate_arrow(ssx, ssy, tsx, tsy)

            svg_connections.append(
                f'  <line x1="{ssx:.1f}" y1="{ssy:.1f}" '
                f'x2="{tsx:.1f}" y2="{tsy:.1f}" '
                f'stroke="{color}" stroke-width="{width}" '
                f'stroke-dasharray="{dash}"/>'
            )
            svg_connections.append(arrow)

        svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{image_width}" height="{image_height}"
     viewBox="0 0 {image_width} {image_height}">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#fafafa;stop-opacity:1" />
      <stop offset="100%" style="stop-color:#f0f0f0;stop-opacity:1" />
    </linearGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="2" dy="2" stdDeviation="2" flood-opacity="0.3"/>
    </filter>
  </defs>

  <rect x="0" y="0" width="{image_width}" height="{image_height}" fill="url(#bgGrad)"/>

  <g id="leader_lines" stroke="#cccccc">
{chr(10).join(svg_leader_lines)}
  </g>

  <g id="connections">
{chr(10).join(svg_connections)}
  </g>

  <g id="parts" filter="url(#shadow)">
{chr(10).join(svg_parts)}
  </g>

  <g id="labels">
{chr(10).join(svg_labels)}
  </g>

  <g id="legend" transform="translate({image_width - 160}, 10)">
    <rect x="0" y="0" width="150" height="95" fill="#ffffff" stroke="#cccccc" rx="5"/>
    <text x="75" y="20" text-anchor="middle" font-family="Arial" font-size="12" font-weight="bold">Legend</text>
    <rect x="10" y="30" width="15" height="12" fill="#e1f5fe" stroke="#0288d1"/>
    <text x="35" y="40" font-family="Arial" font-size="10">Assembly</text>
    <rect x="10" y="48" width="15" height="12" fill="#f3e5f5" stroke="#7b1fa2"/>
    <text x="35" y="58" font-family="Arial" font-size="10">Subassembly</text>
    <rect x="10" y="66" width="15" height="12" fill="#e8f5e9" stroke="#388e3c"/>
    <text x="35" y="76" font-family="Arial" font-size="10">Part</text>
    <rect x="10" y="84" width="15" height="12" fill="#fff3e0" stroke="#f57c00"/>
    <text x="35" y="94" font-family="Arial" font-size="10">Fastener</text>
  </g>

  <text x="{image_width/2}" y="{image_height - 10}" text-anchor="middle" font-family="Arial" font-size="10" fill="#999999">
    Generated: {datetime.now().isoformat()} | Parts: {len(tree.nodes)} | Depth: {tree.depth}
  </text>
</svg>'''

        return ExplodedViewResponse(
            task_id="",
            svg_content=svg,
            width=image_width,
            height=image_height,
            part_count=len(tree.nodes),
            bounding_boxes=bounding_boxes,
        )

    def generate_assembly_tree_response(
        self,
        tree: AssemblyTree,
        task_id: str = "",
    ) -> AssemblyTreeResponse:
        from app.services.relationship_builder import RelationshipBuilder
        builder = RelationshipBuilder()

        mermaid = builder.tree_to_mermaid(tree)
        newick = builder.tree_to_newick(tree)
        json_data = self._tree_to_json(tree)

        return AssemblyTreeResponse(
            task_id=task_id,
            tree=tree,
            mermaid_code=mermaid,
            newick_format=newick,
            json_data=json_data,
        )

    def generate_tree_diagram_svg(
        self,
        tree: AssemblyTree,
        node_width: int = 140,
        node_height: int = 50,
        level_spacing: int = 100,
        sibling_spacing: int = 20,
    ) -> str:
        if not tree.nodes:
            return self._empty_svg(800, 300, "No assembly tree data")

        node_map: dict[str, PartNode] = {n.mark_number: n for n in tree.nodes}
        children_map: dict[str, list[str]] = {}
        for edge in tree.edges:
            if edge.source not in children_map:
                children_map[edge.source] = []
            children_map[edge.source].append(edge.target)

        roots = [n for n in tree.nodes if n.level == 0]
        if not roots:
            roots = [tree.nodes[0]]

        node_positions: dict[str, tuple[float, float]] = {}

        def layout_subtree(node_id: str, x: float, y: float, level: int) -> float:
            node = node_map[node_id]
            children = children_map.get(node_id, [])
            if not children:
                node_positions[node_id] = (x, y)
                return x

            total_width = len(children) * node_width + (len(children) - 1) * sibling_spacing
            start_x = x - total_width / 2 + node_width / 2
            next_x = start_x

            for child in children:
                next_x = layout_subtree(child, next_x, y + node_height + level_spacing, level + 1)
                next_x += node_width + sibling_spacing

            center_x = start_x + (next_x - start_x - node_width - sibling_spacing) / 2
            node_positions[node_id] = (center_x, y)
            return center_x

        max_x = 0
        max_y = 0

        for i, root in enumerate(roots):
            root_x = node_width + i * (node_width + 50)
            center_x = layout_subtree(root.mark_number, root_x, node_height / 2 + 20, 0)
            node_positions[root.mark_number] = (center_x, node_height / 2 + 20)

        for pos in node_positions.values():
            max_x = max(max_x, pos[0] + node_width / 2)
            max_y = max(max_y, pos[1] + node_height / 2)

        image_width = int(max_x + 60)
        image_height = int(max_y + 60)

        svg_parts: list[str] = []
        svg_connections: list[str] = []
        svg_labels: list[str] = []

        for edge in tree.edges:
            src_pos = node_positions.get(edge.source)
            tgt_pos = node_positions.get(edge.target)
            if not src_pos or not tgt_pos:
                continue
            sx, sy = src_pos
            tx, ty = tgt_pos

            sy += node_height / 2
            ty -= node_height / 2

            color = "#9e9e9e"
            if edge.connection_type == "contain":
                color = "#7e57c2"
            elif edge.connection_type == "fasten":
                color = "#ffa726"
            elif edge.connection_type == "attach":
                color = "#66bb6a"

            mid_y = (sy + ty) / 2
            svg_connections.append(
                f'  <path d="M{sx:.1f},{sy:.1f} V{mid_y:.1f} H{tx:.1f} V{ty:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="2"/>'
            )

        for node in tree.nodes:
            pos = node_positions.get(node.mark_number)
            if not pos:
                continue
            x, y = pos

            part_color = self.type_colors.get(node.part_type, "#e8f5e9")
            stroke_color = self.type_stroke_colors.get(node.part_type, "#388e3c")

            svg_parts.append(
                f'  <rect x="{x - node_width/2:.1f}" y="{y - node_height/2:.1f}" '
                f'width="{node_width}" height="{node_height}" '
                f'rx="8" ry="8" '
                f'fill="{part_color}" '
                f'stroke="{stroke_color}" stroke-width="2" '
                f'data-mark="{node.mark_number}" '
                f'data-type="{node.part_type}"/>'
            )

            svg_labels.append(
                f'  <text x="{x:.1f}" y="{y - 5:.1f}" '
                f'text-anchor="middle" font-family="Arial, sans-serif" '
                f'font-size="12" font-weight="bold" '
                f'fill="#333333">{node.mark_number}</text>'
            )
            svg_labels.append(
                f'  <text x="{x:.1f}" y="{y + 12:.1f}" '
                f'text-anchor="middle" font-family="Arial, sans-serif" '
                f'font-size="10" '
                f'fill="#666666">{node.description[:18]}</text>'
            )

        svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{image_width}" height="{image_height}"
     viewBox="0 0 {image_width} {image_height}">
  <defs>
    <linearGradient id="treeBgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#ffffff;stop-opacity:1" />
      <stop offset="100%" style="stop-color:#f5f5f5;stop-opacity:1" />
    </linearGradient>
  </defs>

  <rect x="0" y="0" width="{image_width}" height="{image_height}" fill="url(#treeBgGrad)"/>

  <g id="tree_connections">
{chr(10).join(svg_connections)}
  </g>

  <g id="tree_nodes">
{chr(10).join(svg_parts)}
  </g>

  <g id="tree_labels">
{chr(10).join(svg_labels)}
  </g>

  <text x="{image_width/2}" y="{image_height - 10}" text-anchor="middle" font-family="Arial" font-size="10" fill="#999999">
    Assembly Tree | Parts: {len(tree.nodes)} | Depth: {tree.depth}
  </text>
</svg>'''
        return svg

    def _generate_arrow(self, x1: float, y1: float, x2: float, y2: float) -> str:
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx ** 2 + dy ** 2)
        if length < 1e-6:
            return ""
        ux = dx / length
        uy = dy / length

        arrow_size = 8
        px = x2 - ux * arrow_size
        py = y2 - uy * arrow_size
        perp_x = -uy * arrow_size * 0.5
        perp_y = ux * arrow_size * 0.5

        return (
            f'  <polygon points="{x2:.1f},{y2:.1f} '
            f'{px + perp_x:.1f},{py + perp_y:.1f} '
            f'{px - perp_x:.1f},{py - perp_y:.1f}" '
            f'fill="#9e9e9e"/>'
        )

    @staticmethod
    def _empty_svg(width: int, height: int, message: str) -> str:
        return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#fafafa"/>
  <text x="{width/2}" y="{height/2}" text-anchor="middle" font-family="Arial" font-size="14" fill="#999">{message}</text>
</svg>'''

    @staticmethod
    def _tree_to_json(tree: AssemblyTree) -> dict:
        node_map: dict[str, PartNode] = {n.mark_number: n for n in tree.nodes}
        children_map: dict[str, list[str]] = {}
        for edge in tree.edges:
            if edge.source not in children_map:
                children_map[edge.source] = []
            children_map[edge.source].append(edge.target)

        edges_by_type: dict[str, int] = {}
        for edge in tree.edges:
            t = edge.connection_type
            edges_by_type[t] = edges_by_type.get(t, 0) + 1

        parts_by_type: dict[str, int] = {}
        for node in tree.nodes:
            t = node.part_type
            parts_by_type[t] = parts_by_type.get(t, 0) + 1

        def build_node(node_id: str) -> dict:
            node = node_map[node_id]
            children = children_map.get(node_id, [])
            return {
                "mark_number": node.mark_number,
                "description": node.description,
                "part_type": node.part_type,
                "level": node.level,
                "position": {"x": node.position[0], "y": node.position[1]},
                "exploded_position": {
                    "x": node.exploded_position[0],
                    "y": node.exploded_position[1],
                    "z": node.exploded_position[2],
                },
                "children": [build_node(c) for c in children],
            }

        roots = [n.mark_number for n in tree.nodes if n.level == 0]
        if not roots and tree.nodes:
            roots = [tree.nodes[0].mark_number]

        return {
            "root": roots,
            "tree": [build_node(r) for r in roots],
            "stats": {
                "total_parts": tree.total_parts,
                "max_depth": tree.depth,
                "parts_by_type": parts_by_type,
                "edges_by_type": edges_by_type,
            },
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "type": e.connection_type,
                    "confidence": e.confidence,
                    "description": e.description,
                }
                for e in tree.edges
            ],
        }
