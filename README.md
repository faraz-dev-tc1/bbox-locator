# BBox Locator Service (Gemini-Augmented)

A standalone microservice that provides pixel-perfect bounding box coordinates for text queries in documents (PDFs and Images). It combines the precision of **Google Cloud Vision OCR** with the semantic reasoning of **Gemini 2.5 Flash**.

## Features
- **Semantic Search:** Uses Gemini to map user queries (e.g., "Full Name") to specific OCR blocks, even if they don't match exactly.
- **Parallel Processing:** Multi-page PDFs are processed concurrently for low latency.
- **Normalized Coordinates:** Returns coordinates on a `0-1000` grid, making it easy to overlay highlights on any UI.
- **Hybrid Matching:** Falls back to fuzzy/string matching if semantic mapping is unavailable.
- **Zero-System Dependencies:** Uses `PyMuPDF` for PDF rendering, avoiding the need for Poppler/system-level libraries.

## Setup

### Prerequisites
- Python 3.10+
- Google Cloud Project with the following APIs enabled:
  - Cloud Vision API
  - Vertex AI API
- Authentication via `GOOGLE_APPLICATION_CREDENTIALS` or `gcloud auth application-default login`.

### Installation
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Start the Server
```bash
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
python main.py
```

### API Interface
The service runs on port `8001` by default.

#### Locate Text
`POST /locate-text`

**Parameters (FormData):**
- `file`: The PDF or image file.
- `schema_text`: The string/concept you want to locate.

**Example Request:**
```bash
curl -X POST http://localhost:8001/locate-text \
  -F "file=@document.pdf" \
  -F "schema_text=Applicant Name"
```

## Architecture
- **main.py:** Single-file entry point following SOLID principles.
- **GoogleVisionOCRProvider:** Handles OCR and grid normalization.
- **GeminiMappingEngine:** Handles semantic query resolution.
- **BBoxCoordinator:** Orchestrates the workflow.
