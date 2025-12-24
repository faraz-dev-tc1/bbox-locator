# BBox Locator Service (Gemini-Augmented)

A standalone microservice that provides pixel-perfect bounding box coordinates for text queries in documents (PDFs and Images). It combines the industrial precision of **Google Cloud Vision OCR** with the semantic intelligence of **Gemini 2.5 Flash**.

## 🧠 The Core Process

This service doesn't just look for text matches; it understands the intent of your query. Here is how it processes a request:

1.  **High-Speed OCR Parallelization:** 
    The document is processed page-by-page in parallel. We use `PyMuPDF` for ultra-fast rendering and send each page to **Google Cloud Vision** to extract raw text and pixel-level coordinates.
2.  **Semantic Mapping (Gemini 2.5 Flash):** 
    Instead of simple string searching, the service sends all extracted OCR blocks to **Gemini**. Gemini maps your query (e.g., "Annual Income") to the most relevant blocks, even if they are in different languages or use different terminology (e.g., "సంవత్సర ఆదాయం").
3.  **Coordinate Normalization:** 
    OCR pixels vary by document DPI and scan quality. This service normalizes all coordinates to a standardized **0-1000 grid**. 
    - `ymin: 500, xmin: 500` always represents the exact center of the page, regardless of its original resolution.
4.  **Hybrid Fallback:** 
    If Gemini's semantic mapping is unavailable or returns no results, the system automatically falls back to a high-speed fuzzy search to ensure you get a result if a literal match exists.

---

## 🛠 Setup & Installation

### 1. Prerequisites
- Python 3.10+
- A Google Cloud Project with these APIs enabled:
  - **Cloud Vision API**
  - **Vertex AI API**
- Local authentication via:
  ```bash
  gcloud auth application-default login
  ```

### 2. Installation
```bash
# Clone or move to the directory
cd bbox-locator

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Use

### 1. Start the Server
Set your Google Cloud environment variables and launch the Uvicorn server:

```bash
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"

python main.py
```

### 2. Locate Text (via API)
Send a `POST` request to the `/locate-text` endpoint.

**Endpoint:** `http://localhost:8001/locate-text`

**Example (cURL):**
```bash
curl -X POST http://localhost:8001/locate-text \
  -F "file=@/path/to/your/document.pdf" \
  -F "schema_text=Applicant Name"
```

### 3. Understanding the Response
The API returns a JSON object containing matches found across all pages.

```json
{
  "query": "Applicant Name",
  "matches": [
    {
      "text": "Faraz Pathan",
      "bbox": {
        "ymin": 201,
        "xmin": 351, 
        "ymax": 246,
        "xmax": 651
      },
      "page": 1,
      "filename": "application.pdf",
      "confidence": 1.0,
      "match_type": "gemini_mapped"
    }
  ],
  "total_found": 1
}
```
- **`bbox` values (0-1000):** Easily usable in frontend canvas or SVG overlays.
- **`match_type`:** `gemini_mapped` indicates a semantic match; `fallback_contains` indicates a literal string match.

---

## 🏗 SOLID Architecture
The codebase is structured for maintainability and extensibility:
- **`IOCRProvider`**: Interface for document processing (Cloud Vision implementation included).
- **`IMappingEngine`**: Interface for query resolution (Gemini 2.5 Flash implementation included).
- **`BBoxCoordinator`**: Orchestrates the service layer, keeping logic decoupled from the API framework.
