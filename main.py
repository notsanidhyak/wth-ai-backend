import os
import re
import io
import json
import numpy as np
import pandas as pd
import fitz
import docx
import requests
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from collections import OrderedDict
from dotenv import load_dotenv
load_dotenv()

# ----------------------------
# Config
# ----------------------------

MWAI_TEXTGEN_URL = os.getenv("MWAI_TEXTGEN_URL", "https://ai-integ.mathworks.com/textgen/api")
MWAI_EMBED_URL = os.getenv("MWAI_EMBED_URL", "https://ai-integ.mathworks.com/embeddings/api")
MWAI_API_KEY = os.getenv("MWAI_API_KEY", "CHANGE_ME")

MWAI_CHAT_MODEL_ID = os.getenv("MWAI_CHAT_MODEL_ID", "gpt-4o-mini-2024-07-18")
MWAI_CHAT_BACKEND = os.getenv("MWAI_CHAT_BACKEND", "openai")

MWAI_EMBED_MODEL_ID = os.getenv("MWAI_EMBED_MODEL_ID", "text-embedding-3-large")
MWAI_EMBED_BACKEND = os.getenv("MWAI_EMBED_BACKEND", "openai")
MWAI_EMBED_DIMENSIONS = int(os.getenv("MWAI_EMBED_DIMENSIONS", "3072"))

TEAM_DB_PATH = os.getenv("TEAM_DB_PATH", "team_database.csv")
RAFTER_TEMPLATE_PATH = os.getenv("RAFTER_TEMPLATE_PATH", "config/rafter_template.txt")

REQUIRED_COLS = [
    "Team name",
    "Main contact",
    "Office Location",
    "Department",
    "Main skills used by this team",
    "With us, you may learn",
    "Description of Team",
    "Team product",
]

app = FastAPI(
    title="EDG AI Backend",
    description="Backend for RAFTER analysis and resume-team matching",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",    
)

# ----------------------------
# Globals
# ----------------------------

TEAM_DF: Optional[pd.DataFrame] = None
TEAM_EMBEDDINGS: Optional[np.ndarray] = None

# ----------------------------
# Helpers
# ----------------------------

def mwai_headers() -> Dict[str, str]:
    if not MWAI_API_KEY or MWAI_API_KEY == "CHANGE_ME":
        raise HTTPException(status_code=401, detail="MWAI_API_KEY missing or invalid.")
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {MWAI_API_KEY}"
    }


def read_file_text(upload: UploadFile) -> str:
    name = (upload.filename or "").lower()
    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file content.")
    if name.endswith(".pdf"):
        doc = fitz.open(stream=raw, filetype="pdf")
        return "\n".join(p.get_text("text") for p in doc).strip()
    if name.endswith(".docx"):
        buf = io.BytesIO(raw)
        d = docx.Document(buf)
        return "\n".join(p.text for p in d.paragraphs).strip()
    raise HTTPException(status_code=400, detail="Unsupported file format. Allowed: PDF, DOCX.")


def load_rafter_template() -> str:
    if RAFTER_TEMPLATE_PATH and os.path.exists(RAFTER_TEMPLATE_PATH):
        with open(RAFTER_TEMPLATE_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return """[RAFTER TEMPLATE]
- Role/Recipient appropriateness
- Actionability & Clarity
- Facts & Evidence
- Tone & Professionalism
- Empathy & Respect
- Readability & Structure
"""


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def _try_json(val):
    """Convert JSON-like strings to Python lists or return original string."""
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def _clean_html(html_text: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    if not isinstance(html_text, str):
        return ""
    text = re.sub(r"<br\s*/?>", "\n", html_text, flags=re.IGNORECASE)
    text = re.sub(r"</?div[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


# ----------------------------
# MWAI: Text Generation for RAFTER feedback
# ----------------------------

def mwai_chat_completion_for_feedback(text_message: str, rafter_template: str) -> Dict[str, Any]:
    response_schema = {
        "AI suggestions": {
            "name": "Feedback",
            "schema": {
                "type": "object",
                "properties": {
                    "general_feedback": {"type": "string"},
                    "sentence_feedback": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string", "enum": ["addition", "deletion", "update"]},
                                "sentence": {"type": "string"},
                                "suggestion": {"type": "string"}
                            },
                            "required": ["action", "sentence", "suggestion"],
                            "additionalProperties": False
                        }
                    }
                },
                "required": ["general_feedback", "sentence_feedback"],
                "additionalProperties": False
            },
            "strict": True
        }
    }

    system_prompt = (
        "You are an assistant that audits and improves messages using the provided RAFTER template. "
        "Return only valid JSON per the schema."
    )

    user_prompt = (
        f"RAFTER template:\n{rafter_template}\n\n"
        f"Message to audit:\n{text_message}\n\n"
        "Provide structured feedback:\n"
        "- general_feedback: concise summary referencing RAFTER checks\n"
        "- sentence_feedback: array of {action, sentence, suggestion}\n"
        f"Respond strictly in JSON format as per the schema mentioned below:\n"
        f"{json.dumps(response_schema)}"
    )

    payload = {
        "mwtype": "mwai/ChatCompletion",
        "model": {
            "id": "gpt-4o-mini-2024-07-18"
        },
        "systemPrompt": system_prompt,
        "message": user_prompt,
    }

    resp = requests.post(MWAI_TEXTGEN_URL, headers=mwai_headers(), data=json.dumps(payload))
    resp.raise_for_status()
    data = resp.json()

    try:
        print( data)  # For debugging
        msg = data["messages"][0]
        choice = msg["choices"][0]
        content = choice["delta"]["content"]
        return json.loads(content)
    except Exception:
        return {"general_feedback": "Unable to parse structured JSON.", "sentence_feedback": []}


def mwai_generate_embeddings(texts: List[str]) -> List[List[float]]:
    if len(texts) > 16:
        texts = texts[:16]
    payload = {
        "mwtype": "embeddings/Generate",
        "model": {"id": MWAI_EMBED_MODEL_ID, "backend": MWAI_EMBED_BACKEND},
        "input": texts,
        "dimensions": MWAI_EMBED_DIMENSIONS
    }
    resp = requests.post(MWAI_EMBED_URL, headers=mwai_headers(), data=json.dumps(payload))
    resp.raise_for_status()
    data = resp.json()
    print(data)
    return data.get("embeddings", [])


# ----------------------------
# Load Teams & Refresh Embeddings
# ----------------------------

def load_team_db() -> pd.DataFrame:
    if not os.path.exists(TEAM_DB_PATH):
        raise HTTPException(status_code=404, detail=f"CSV not found: {TEAM_DB_PATH}")
    df = pd.read_csv(TEAM_DB_PATH)
    for c in REQUIRED_COLS:
        if c not in df.columns:
            raise HTTPException(status_code=400, detail=f"Missing column: {c}")
    return df


def refresh_embeddings():
    global TEAM_DF, TEAM_EMBEDDINGS

    # Load CSV
    TEAM_DF = load_team_db()

    # --- HARD CAP to 16 rows ---
    max_rows = 16
    if len(TEAM_DF) > max_rows:
        TEAM_DF = TEAM_DF.iloc[:max_rows].copy()

    # Prepare descriptions (strings only)
    descriptions = [
        (str(x).strip() if pd.notna(x) else "")
        for x in TEAM_DF["Description of Team"].tolist()
    ]

    # Generate embeddings (batch)
    embeddings = mwai_generate_embeddings(descriptions)

    # If embeddings returned more than 16, cap them as well
    if len(embeddings) > max_rows:
        embeddings = embeddings[:max_rows]

    # If embeddings returned fewer than rows (rare but possible), align down
    if len(embeddings) != len(TEAM_DF):
        # Align to the minimum to avoid index errors
        min_len = min(len(TEAM_DF), len(embeddings))
        TEAM_DF = TEAM_DF.iloc[:min_len].copy()
        embeddings = embeddings[:min_len]

    TEAM_EMBEDDINGS = np.array(embeddings, dtype=np.float32)


# ----------------------------
# Endpoints
# ----------------------------

@app.get("/")
def read_root():
    return {"message": "WTH AI Backend is running."}


@app.post("/analyze-text")
def analyze_text(text: str = Form(...)):
    rafter_template = load_rafter_template()
    feedback = mwai_chat_completion_for_feedback(text, rafter_template)
    return JSONResponse(content=feedback)


@app.post("/match-teams")
def match_teams(file: UploadFile = File(...), top_k: int = 5):
    if TEAM_DF is None or TEAM_EMBEDDINGS is None:
        raise HTTPException(status_code=400, detail="Embeddings not initialized. Call /refresh-team-embeddings first.")

    resume_text = read_file_text(file)
    resume_emb_list = mwai_generate_embeddings([resume_text])
    if not resume_emb_list or not resume_emb_list[0]:
        raise HTTPException(status_code=502, detail="Failed to generate embeddings for resume.")
    resume_vec = np.array(resume_emb_list[0], dtype=np.float32)

    n = min(len(TEAM_DF), TEAM_EMBEDDINGS.shape[0])
    sims = []
    rows = list(TEAM_DF.itertuples(index=False))
    for i in range(n):
        sim = cosine_similarity(resume_vec, TEAM_EMBEDDINGS[i])
        sims.append((sim, rows[i]._asdict()))

    sims.sort(key=lambda x: x[0], reverse=True)
    top_pairs = sims[:max(1, int(top_k))]

    response_obj = OrderedDict()
    for rank, (sim, row_dict) in enumerate(top_pairs, start=1):
        mapped = {
            "Team name": row_dict.get("_0", ""),
            "Main contact": row_dict.get("_1", ""),
            "Office Location": _try_json(row_dict.get("_2", "")),
            "Department": row_dict.get("Department", ""),
            "Main skills used by this team": _try_json(row_dict.get("_4", "")),
            "With us, you may learn": _try_json(row_dict.get("_5", "")),
            "Description of Team": _clean_html(row_dict.get("_6", "")),
            "Team product": _try_json(row_dict.get("_7", "")),
            "_similarity": round(float(sim), 4)
        }
        response_obj[f"team {rank}"] = mapped

    return JSONResponse(content=response_obj)


@app.post("/refresh-team-embeddings")
def refresh_team_embeddings():
    refresh_embeddings()
    return {"status": "ok", "rows": len(TEAM_DF), "dimensions": MWAI_EMBED_DIMENSIONS}

# ----------------------------
