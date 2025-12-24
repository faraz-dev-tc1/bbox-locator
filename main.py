import os
import io
import re
import math
import json
import logging
import concurrent.futures
from typing import List, Dict, Any, Optional, Protocol, Union
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google.cloud import vision
import fitz  # PyMuPDF
from PIL import Image
import uvicorn

import vertexai
from vertexai.generative_models import GenerativeModel, Part

# --- CONFIGURATION & LOGGING ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bbox_api")

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION") or "us-central1"

if PROJECT_ID:
    logger.info(f"Initializing Vertex AI with project={PROJECT_ID}, location={LOCATION}")
    vertexai.init(project=PROJECT_ID, location=LOCATION)
else:
    logger.warning("GOOGLE_CLOUD_PROJECT not set. Vertex AI features may fail.")

# --- MODELS ---

class BBox(BaseModel):
    ymin: int
    xmin: int
    ymax: int
    xmax: int

class OCRBlock(BaseModel):
    id: str
    text: str
    bbox: BBox
    page: int
    filename: str
    width: int
    height: int

class SearchMatch(BaseModel):
    text: str
    bbox: BBox
    page: int
    filename: str
    confidence: float
    match_type: str  # "gemini_mapped", "exact", "partial"

class BBoxResponse(BaseModel):
    query: str
    matches: List[SearchMatch]
    total_found: int

# --- INTERFACES (SOLID) ---

class IOCRProvider(Protocol):
    def perform_ocr(self, content: bytes, filename: str, mime_type: str) -> List[OCRBlock]:
        ...

class IMappingEngine(Protocol):
    def map_query_to_blocks(self, query: str, blocks: List[OCRBlock]) -> List[str]:
        ...

# --- IMPLEMENTATIONS ---

class GoogleVisionOCRProvider:
    """
    Cloud Vision OCR Provider using PyMuPDF for PDF rendering.
    """
    def __init__(self):
        self.client = vision.ImageAnnotatorClient()

    def perform_ocr(self, content: bytes, filename: str, mime_type: str) -> List[OCRBlock]:
        images = self._prepare_images(content, mime_type)
        all_blocks = []

        def process_page(args):
            pnum, img_data, width, height = args
            
            vision_image = vision.Image(content=img_data)
            response = self.client.document_text_detection(image=vision_image)
            
            if response.error.message:
                logger.error(f"Vision API Error for {filename} p{pnum}: {response.error.message}")
                return []

            page_blocks = []
            if response.full_text_annotation:
                for page in response.full_text_annotation.pages:
                    for b_idx, block in enumerate(page.blocks):
                        for p_idx, paragraph in enumerate(block.paragraphs):
                            para_text = "".join(["".join([s.text for s in w.symbols]) + " " for w in paragraph.words]).strip()
                            
                            if not para_text:
                                continue

                            vertices = paragraph.bounding_box.vertices
                            px = [p.x for p in vertices if hasattr(p, 'x')]
                            py = [p.y for p in vertices if hasattr(p, 'y')]
                            
                            if px and py:
                                # ID format: P{pnum}B{b_idx}P{p_idx}
                                block_id = f"P{pnum}B{b_idx}P{p_idx}"
                                page_blocks.append(OCRBlock(
                                    id=block_id,
                                    text=para_text,
                                    bbox=self._normalize_bbox(min(py), min(px), max(py), max(px), width, height),
                                    page=pnum,
                                    filename=filename,
                                    width=width,
                                    height=height
                                ))
            return page_blocks

        # Prepare image bytes for Vision API
        processing_args = []
        for i, img in enumerate(images, start=1):
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            processing_args.append((i, buf.getvalue(), img.width, img.height))

        # Parallelize page OCR
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(images), 10)) as executor:
            futures = [executor.submit(process_page, arg) for arg in processing_args]
            for f in concurrent.futures.as_completed(futures):
                all_blocks.extend(f.result())

        return sorted(all_blocks, key=lambda x: (x.page, x.bbox.ymin))

    def _prepare_images(self, content: bytes, mime_type: str) -> List[Image.Image]:
        if mime_type == "application/pdf":
            # Use PyMuPDF (fitz) instead of pdf2image to avoid Poppler dependency
            pdf_doc = fitz.open(stream=content, filetype="pdf")
            images = []
            for page in pdf_doc:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better OCR
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(img)
            return images
        elif mime_type.startswith("image/"):
            return [Image.open(io.BytesIO(content))]
        else:
            raise ValueError(f"Unsupported MIME type: {mime_type}")

    def _normalize_bbox(self, ymin, xmin, ymax, xmax, width, height) -> BBox:
        return BBox(
            ymin=max(0, min(1000, round((ymin / height) * 1000))),
            xmin=max(0, min(1000, round((xmin / width) * 1000))),
            ymax=max(0, min(1000, round((ymax / height) * 1000))),
            xmax=max(0, min(1000, round((xmax / width) * 1000)))
        )

class GeminiMappingEngine:
    """
    Uses Gemini 2.5 Flash to map a query to OCR block IDs.
    """
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model = GenerativeModel(model_name)

    def map_query_to_blocks(self, query: str, blocks: List[OCRBlock]) -> List[str]:
        # Format OCR text for Gemini
        ocr_dump = ""
        for b in blocks:
            ocr_dump += f"[{b.id}] {b.text}\n"

        prompt = f"""
You are a document extraction assistant. Given a list of OCR blocks with IDs and text, find the blocks that exactly or semantically correspond to the user's query.

Query: "{query}"

OCR Blocks:
{ocr_dump}

Identify the block IDs that match this query. Return ONLY a JSON list of block IDs. 
If no clear match is found, return an empty list [].
Example Result: ["P1B4P0", "P2B1P1"]
"""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json", "temperature": 0.0}
            )
            data = json.loads(response.text)
            if isinstance(data, list):
                return data
            return []
        except Exception as e:
            logger.error(f"Gemini Mapping failed: {e}")
            return []

# --- SERVICE ---

class BBoxCoordinator:
    """
    Orchestrates OCR and Gemini Mapping.
    """
    def __init__(self, ocr: IOCRProvider, mapper: IMappingEngine):
        self.ocr = ocr
        self.mapper = mapper

    async def find_coordinates(self, file_content: bytes, filename: str, mime_type: str, text: str) -> List[SearchMatch]:
        # 1. OCR Stage
        blocks = self.ocr.perform_ocr(file_content, filename, mime_type)
        if not blocks:
            return []

        # 2. Gemini Mapping Stage
        matched_ids = self.mapper.map_query_to_blocks(text, blocks)
        
        # 3. Resolution Stage
        block_map = {b.id: b for b in blocks}
        matches = []
        for mid in matched_ids:
            if mid in block_map:
                b = block_map[mid]
                matches.append(SearchMatch(
                    text=b.text,
                    bbox=b.bbox,
                    page=b.page,
                    filename=b.filename,
                    confidence=1.0, 
                    match_type="gemini_mapped"
                ))
        
        # Fallback: If Gemini failed but we find an exact match in code
        if not matches:
            q = text.lower().strip()
            for b in blocks:
                if q in b.text.lower():
                    matches.append(SearchMatch(
                        text=b.text,
                        bbox=b.bbox,
                        page=b.page,
                        filename=b.filename,
                        confidence=0.9,
                        match_type="fallback_contains"
                    ))

        return matches

# --- WEB API ---

app = FastAPI(title="Gemini-Augmented BBox API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# DI
ocr_provider = GoogleVisionOCRProvider()
mapping_engine = GeminiMappingEngine()
coordinator = BBoxCoordinator(ocr_provider, mapping_engine)

@app.post("/locate-text", response_model=BBoxResponse)
async def locate_text(
    schema_text: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Locates text in a document using Cloud Vision OCR and Gemini 2.5 Flash for semantic mapping.
    """
    content = await file.read()
    mime_type = file.content_type or "application/pdf"
    
    try:
        matches = await coordinator.find_coordinates(content, file.filename, mime_type, schema_text)
        return BBoxResponse(
            query=schema_text,
            matches=matches,
            total_found=len(matches)
        )
    except Exception as e:
        logger.exception("BBox lookup failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
