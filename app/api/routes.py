from __future__ import annotations

import os
import uuid
from pathlib import Path

import aiofiles
import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from loguru import logger

from app.config import settings
from app.models.schemas import (
    AssociateRequest,
    AssociationResult,
    DrawingParseResult,
    HealthResponse,
    ProcessResult,
    UploadResponse,
)
from app.services.drawing_parser import DrawingParser
from app.services.mark_detector import MarkDetector
from app.services.ocr_recognizer import OCRRecognizer
from app.services.text_associator import TextAssociator

router = APIRouter(prefix="/api/v1", tags=["patent-mark"])

drawing_parser = DrawingParser()
mark_detector = MarkDetector()
ocr_recognizer = OCRRecognizer()
text_associator = TextAssociator()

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
