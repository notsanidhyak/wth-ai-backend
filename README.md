# EDG AI Backend

A FastAPI-based backend that provides two AI-powered features:

1. **Analyze Text (RAFTER)**  
   Audits a text message against a RAFTER template and returns structured feedback.

2. **Match Teams**  
   Matches a resume (PDF/DOCX) to potential teams based on semantic similarity using embeddings.

---

## ✅ Endpoints

### 1. `/refresh-team-embeddings`  
**Method:** `POST`  
**Purpose:** Load team CSV and compute embeddings for team descriptions.  
**Call this first after any CSV changes.**

---

### 2. `/match-teams`  
**Method:** `POST`  
**Body:** `multipart/form-data`  
- `file`: Resume file (`.pdf` or `.docx`)  
- `top_k`: Optional, number of matches (default = 5)  

**Response:**  
```json
{
  "team 1": {
    "Team name": "...",
    "Main contact": "...",
    "Office Location": ["IN-Bangalore"],
    "Department": "...",
    "Main skills used by this team": [...],
    "With us, you may learn": [...],
    "Description of Team": "...",
    "Team product": [...],
    "_similarity": 0.8429
  },
  "team 2": { ... }
}
```

---

### 3. `/analyze-text`  
**Method:** `POST`  
**Body:** `multipart/form-data`  
- `text`: Message to audit  

**Response:**  
```json
{
  "general_feedback": "Concise summary referencing RAFTER checks...",
  "sentence_feedback": [
    { "action": "update", "sentence": "...", "suggestion": "..." },
    { "action": "addition", "sentence": "", "suggestion": "..." }
  ]
}
```

---

## ✅ Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set environment variables:
   ```bash
   export MWAI_API_KEY="your_api_key"
   export TEAM_DB_PATH="/path/to/team_database.csv"
   export MWAI_TEXTGEN_URL="https://ai-integ.mathworks.com/textgen/api"
   export MWAI_EMBED_URL="https://ai-integ.mathworks.com/embeddings/api"
   ```

3. Run the app:
   ```bash
   uvicorn main:app --reload
   ```

---

## ✅ CSV Columns

- `Team name`
- `Main contact`
- `Office Location`
- `Department`
- `Main skills used by this team`
- `With us, you may learn`
- `Description of Team`
- `Team product`

---

## ✅ Docs

FastAPI provides interactive docs by default:
- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---
