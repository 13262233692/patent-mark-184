from __future__ import annotations

import os
import uuid
from datetime import datetime
from pathlib import Path

import aiofiles
import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from loguru import logger

from app.config import settings
from app.models.schemas import (
    AssemblyTreeResponse,
    AssociateRequest,
    AssociationResult,
    DiagramRequest,
    DiagramResult,
    DrawingParseResult,
    ExplodedViewResponse,
    HealthResponse,
    ProcessResult,
    UploadResponse,
)
from app.services.diagram_generator import DiagramGenerator
from app.services.drawing_parser import DrawingParser
from app.services.mark_detector import MarkDetector
from app.services.ocr_recognizer import OCRRecognizer
from app.services.relationship_builder import RelationshipBuilder
from app.services.text_associator import TextAssociator

router = APIRouter(prefix="/api/v1", tags=["patent-mark"])

drawing_parser = DrawingParser()
mark_detector = MarkDetector()
ocr_recognizer = OCRRecognizer()
text_associator = TextAssociator()
relationship_builder = RelationshipBuilder()
diagram_generator = DiagramGenerator()

_task_store: dict[str, dict] = {}


@router.on_event("startup")
async def startup():
    Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    Path(settings.RESULT_DIR).mkdir(parents=True, exist_ok=True)
    mark_detector.load_model()
    ocr_recognizer.initialize()
    logger.info("Patent Mark Recognition Service started")


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        model_loaded=mark_detector.is_model_loaded,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_drawing(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported")

    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds limit")

    task_id = str(uuid.uuid4())
    upload_dir = Path(settings.UPLOAD_DIR)
    file_extension = Path(file.filename or "image.png").suffix or ".png"
    file_path = upload_dir / f"{task_id}{file_extension}"

    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)

    _task_store[task_id] = {
        "file_path": str(file_path),
        "filename": file.filename or "unknown",
        "status": "uploaded",
    }

    return UploadResponse(
        task_id=task_id,
        filename=file.filename or "unknown",
        message="File uploaded successfully",
    )


@router.post("/process/{task_id}", response_model=ProcessResult)
async def process_drawing(task_id: str):
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    file_path = task["file_path"]

    if not Path(file_path).exists():
        raise HTTPException(status_code=404, detail="Uploaded file not found")

    try:
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to read image file")

        drawing_info = drawing_parser.parse(image)

        detected_marks = mark_detector.detect(image)
        detected_marks = mark_detector.filter_small_regions(detected_marks)
        detected_marks = mark_detector.merge_overlapping_regions(detected_marks)

        ocr_results = ocr_recognizer.recognize(image, detected_marks)

        mark_list = [r.mark_number for r in ocr_results if r.mark_number]

        task["status"] = "processed"
        task["drawing_info"] = drawing_info
        task["detected_marks"] = detected_marks
        task["ocr_results"] = ocr_results
        task["mark_list"] = mark_list
        task["image_shape"] = image.shape

        return ProcessResult(
            task_id=task_id,
            drawing_info=drawing_info,
            detected_marks=detected_marks,
            ocr_results=ocr_results,
            mark_list=mark_list,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        return ProcessResult(
            task_id=task_id,
            drawing_info=DrawingParseResult(image_width=0, image_height=0),
            error=str(e),
        )


@router.post("/associate", response_model=list[AssociationResult])
async def associate_marks(request: AssociateRequest):
    task_id = request.task_id
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    if task.get("status") != "processed":
        raise HTTPException(status_code=400, detail="Drawing must be processed first")

    ocr_results = task.get("ocr_results", [])
    detected_marks = task.get("detected_marks", [])

    associations = text_associator.associate(
        ocr_results=ocr_results,
        detected_marks=detected_marks,
        specification_text=request.specification_text,
    )

    task["associations"] = associations
    task["status"] = "associated"

    return associations


@router.post("/full-process", response_model=ProcessResult)
async def full_process(
    file: UploadFile = File(...),
    specification_text: str = "",
):
    upload_resp = await upload_drawing(file)

    process_resp = await process_drawing(upload_resp.task_id)

    if specification_text and process_resp.ocr_results:
        req = AssociateRequest(
            task_id=upload_resp.task_id,
            specification_text=specification_text,
        )
        associations = await associate_marks(req)
        process_resp.associations = associations
        process_resp.mark_list = text_associator.build_mark_list(associations)

    return process_resp


@router.get("/results/{task_id}", response_model=ProcessResult)
async def get_results(task_id: str):
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    return ProcessResult(
        task_id=task_id,
        drawing_info=task.get("drawing_info", DrawingParseResult(image_width=0, image_height=0)),
        detected_marks=task.get("detected_marks", []),
        ocr_results=task.get("ocr_results", []),
        associations=task.get("associations", []),
        mark_list=task.get("mark_list", []),
    )


@router.post("/build-tree", response_model=AssemblyTreeResponse)
async def build_assembly_tree(request: DiagramRequest):
    task_id = request.task_id
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    associations = task.get("associations", [])
    if not associations:
        raise HTTPException(status_code=400, detail="No associations found. Please run associate first.")

    detected_marks = task.get("detected_marks", [])

    tree = relationship_builder.build_assembly_tree(
        associations=associations,
        detected_marks=detected_marks,
        root_part=request.root_part,
    )

    exploded_positions = relationship_builder.compute_exploded_positions(
        tree=tree,
        spacing=request.explode_spacing,
        direction=request.direction,
    )

    for node in tree.nodes:
        if node.mark_number in exploded_positions:
            node.exploded_position = exploded_positions[node.mark_number]

    response = diagram_generator.generate_assembly_tree_response(
        tree=tree,
        task_id=task_id,
    )

    task["assembly_tree"] = tree
    task["exploded_positions"] = exploded_positions
    task["diagram_request"] = request.model_dump()

    return response


@router.post("/exploded-view", response_model=ExplodedViewResponse)
async def generate_exploded_view(request: DiagramRequest):
    task_id = request.task_id
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    associations = task.get("associations", [])
    if not associations:
        raise HTTPException(status_code=400, detail="No associations found. Please run associate first.")

    detected_marks = task.get("detected_marks", [])

    tree = task.get("assembly_tree")
    if tree is None:
        tree = relationship_builder.build_assembly_tree(
            associations=associations,
            detected_marks=detected_marks,
            root_part=request.root_part,
        )
        task["assembly_tree"] = tree

    exploded_positions = task.get("exploded_positions")
    if exploded_positions is None:
        exploded_positions = relationship_builder.compute_exploded_positions(
            tree=tree,
            spacing=request.explode_spacing,
            direction=request.direction,
        )
        task["exploded_positions"] = exploded_positions

    image_shape = task.get("image_shape", (600, 800, 3))
    img_h, img_w = image_shape[:2]

    exploded = diagram_generator.generate_exploded_view(
        tree=tree,
        exploded_positions=exploded_positions,
        image_width=max(img_w, 1000),
        image_height=max(img_h, 800),
        padding=80,
    )
    exploded.task_id = task_id

    svg_path = Path(settings.RESULT_DIR) / f"{task_id}_exploded.svg"
    svg_path.write_text(exploded.svg_content, encoding="utf-8")
    task["exploded_svg_path"] = str(svg_path)

    return exploded


@router.get("/exploded-view/{task_id}/svg", responses={200: {"content": {"image/svg+xml": {}}}})
async def get_exploded_svg(task_id: str):
    from fastapi.responses import Response

    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    svg_path = task.get("exploded_svg_path")
    svg_content = task.get("exploded_svg_content")

    if svg_content is None and svg_path and Path(svg_path).exists():
        svg_content = Path(svg_path).read_text(encoding="utf-8")

    if svg_content is None:
        raise HTTPException(
            status_code=404,
            detail="Exploded view not generated. Call POST /exploded-view first.",
        )

    return Response(content=svg_content, media_type="image/svg+xml")


@router.get("/tree-view/{task_id}/svg", responses={200: {"content": {"image/svg+xml": {}}}})
async def get_tree_svg(task_id: str):
    from fastapi.responses import Response

    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    tree = task.get("assembly_tree")

    if tree is None:
        raise HTTPException(
            status_code=404,
            detail="Assembly tree not built. Call POST /build-tree first.",
        )

    svg_content = diagram_generator.generate_tree_diagram_svg(tree)

    svg_path = Path(settings.RESULT_DIR) / f"{task_id}_tree.svg"
    svg_path.write_text(svg_content, encoding="utf-8")
    task["tree_svg_path"] = str(svg_path)

    return Response(content=svg_content, media_type="image/svg+xml")


@router.post("/generate-diagrams", response_model=DiagramResult)
async def generate_all_diagrams(request: DiagramRequest):
    task_id = request.task_id
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    tree_resp = await build_assembly_tree(request)
    exploded_resp = await generate_exploded_view(request)

    result = DiagramResult(
        task_id=task_id,
        assembly_tree=tree_resp,
        exploded_view=exploded_resp,
        generated_at=datetime.now().isoformat(),
    )

    _task_store[task_id]["diagram_result"] = result.model_dump()

    return result


@router.get("/diagrams/{task_id}", response_model=DiagramResult)
async def get_diagrams(task_id: str):
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    diagram_data = task.get("diagram_result")
    if diagram_data is None:
        raise HTTPException(
            status_code=404,
            detail="Diagrams not generated. Call POST /generate-diagrams first.",
        )

    return DiagramResult(**diagram_data)


@router.get("/tree-view/{task_id}/mermaid")
async def get_mermaid_tree(task_id: str):
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    tree = task.get("assembly_tree")

    if tree is None:
        raise HTTPException(
            status_code=404,
            detail="Assembly tree not built. Call POST /build-tree first.",
        )

    mermaid = relationship_builder.tree_to_mermaid(tree)
    return {"task_id": task_id, "mermaid": mermaid}


@router.get("/tree-view/{task_id}/newick")
async def get_newick_tree(task_id: str):
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task = _task_store[task_id]
    tree = task.get("assembly_tree")

    if tree is None:
        raise HTTPException(
            status_code=404,
            detail="Assembly tree not built. Call POST /build-tree first.",
        )

    newick = relationship_builder.tree_to_newick(tree)
    return {"task_id": task_id, "newick": newick}
