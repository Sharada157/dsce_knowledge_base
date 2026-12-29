"""
FastAPI Backend for DSCE RAG Chatbot
Provides conversational RAG with:
- Source link citations
- Multi-turn conversation memory
- Grounded "I don't know" fallback with verified campus contacts
- Contextual suggested follow-up questions
"""

import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Environment configuration for low-memory cloud deployment
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from typing import Dict, Generator, List, Optional, Any
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

from auth_service import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    authenticate_user,
    create_session_token,
    export_admin_csv,
    get_admin_overview,
    init_auth_db,
    log_user_query,
    register_user,
    verify_session_token,
)
from jobs_service import (
    is_job_vacancy_query,
    fetch_hybrid_job_vacancies,
    format_jobs_context,
)

# Load environment variables (.env)
load_dotenv()

# Configuration
CHROMA_DATA_PATH = Path("./chroma_db").resolve()
COLLECTION_NAME = "dsce_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Pin model cache to project repository when populated (Render build -> runtime), else fall back to home cache
PROJECT_CACHE = Path("./.hf_cache").resolve()
_has_proj_cache = PROJECT_CACHE.exists() and any(PROJECT_CACHE.iterdir())
_home_hub_cache = Path.home() / ".cache" / "huggingface" / "hub" / f"models--sentence-transformers--{EMBEDDING_MODEL}"

if _has_proj_cache:
    os.environ["HF_HOME"] = str(PROJECT_CACHE)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(PROJECT_CACHE)
    os.environ["TRANSFORMERS_CACHE"] = str(PROJECT_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
elif _home_hub_cache.exists():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Initialize ChromaDB client & embedding function (thread-safe singleton)
chroma_client = None
collection = None
_cached_embedding_fn = None
_EMBEDDING_LOCK = threading.Lock()


def _load_embedding_fn_unlocked():
    """Load SentenceTransformer embedding function once (caller must hold _EMBEDDING_LOCK)."""
    global _cached_embedding_fn
    if _cached_embedding_fn is not None:
        return _cached_embedding_fn

    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    for attempt in range(2):
        try:
            _cached_embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=EMBEDDING_MODEL,
                device="cpu",
            )
            return _cached_embedding_fn
        except Exception:
            if attempt == 1:
                raise
            time.sleep(0.6)

    return _cached_embedding_fn


def get_embedding_fn():
    """Returns singleton embedding function, thread-safe for background warm-up and low-memory cloud runtimes."""
    if _cached_embedding_fn is not None:
        return _cached_embedding_fn
    with _EMBEDDING_LOCK:
        return _load_embedding_fn_unlocked()


def get_or_refresh_collection(force_refresh: bool = False):
    """Retrieve or re-initialize ChromaDB collection safely."""
    global chroma_client, collection
    if not CHROMA_DATA_PATH.exists():
        return None
    with _EMBEDDING_LOCK:
        if collection is not None and not force_refresh:
            return collection
        try:
            chroma_client = chromadb.PersistentClient(path=str(CHROMA_DATA_PATH))
            embedding_fn = _load_embedding_fn_unlocked()
            collection = chroma_client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
            return collection
        except Exception as e:
            print(f"[WARNING] Could not load ChromaDB: {e}")
            return None

# Collection pre-warms in a background thread inside FastAPI lifespan after Uvicorn binds $PORT

# In-memory session memory: {session_id: [{"role": "user"|"assistant", "content": "..."}]}
session_store: Dict[str, List[Dict[str, str]]] = {}

# Out-of-Domain Detection & Guardrails
CAMPUS_KEYWORDS = {
    "dsce", "dayananda", "sagar", "college", "campus", "vtu", "comedk", "comed-k",
    "kcet", "cet", "pgcet", "gate", "admission", "admissions", "fee", "fees", "hostel",
    "hostels", "mess", "curfew", "outpass", "warden", "placement", "placements", "salary",
    "package", "packages", "attendance", "nsar", "iat", "cie", "see", "exam", "exams",
    "autonomous", "semester", "syllabus", "course", "courses", "engineering", "b.e",
    "be", "m.tech", "mba", "mca", "branch", "branches", "cse", "aiml", "ise", "ece",
    "eee", "mech", "civil", "biotech", "ai", "furore", "point blank", "club", "clubs",
    "library", "canteen", "shavige", "kumaraswamy", "layout", "bangalore", "bengaluru",
    "metro", "bmtc", "15-e", "15e", "kadirenahalli", "banashankari", "jp nagar",
    "dsu", "dsatm", "management quota", "quota", "cutoff", "cutoffs", "ranking", "nirf",
    "naac", "nba", "derbi", "cil", "scholarship", "scholarships", "principal", "hod",
    "building", "room", "counter", "challan", "eligibility", "documents", "verification",
    "calendar", "calander", "academic", "schedule", "faculty", "professor", "professors",
    "lab", "labs", "laboratory", "laboratories", "scheme", "curriculum", "grievance",
    "ragging", "anti-ragging", "committee", "committees", "research", "department", "departments",
    "phd", "doctoral", "fellowship", "m.sc", "specialisations", "specializations",
    "iedc", "incubation", "startup", "startups", "sports", "fitness", "athletics",
    "counselling", "counseling", "aicte", "disclosure", "trust", "mgvp", "history", "photography"
}

OUT_OF_DOMAIN_PATTERNS = [
    r"\b(who is|who was)\s+(ronaldo|cristiano|messi|neymar|mbappe|dhoni|virat|kohli|sachin|rohit|modi|biden|trump|putin|obama|musk|elon|einstein|newton|shakespeare|gandhi|nehru)\b",
    r"\b(write|give|generate|create)\s+(a\s+|me\s+)?(python|java|c\+\+|c#|javascript|sql|html|css|code|script|program|function|algorithm)\b",
    r"\b(fibonacci|factorial|palindrome|bubble sort|quick sort|binary search|leetcode|hackerrank|codechef)\b",
    r"\b(weather in|temperature in|capital of|currency of|population of|president of|prime minister of)\b",
    r"\b(tell me a joke|write a poem|write a song|movie recommendation|recipe for|how to cook)\b",
    r"\b(what is the capital|who won the|fifa|world cup|ipl|champions league|ballon d'or)\b"
]

OUT_OF_DOMAIN_RESPONSE = (
    "I am specifically designed as the **Dayananda Sagar College of Engineering (DSCE) Campus & Career Assistant**.\n\n"
    "I can answer questions related to **DSCE** — including admissions, 2026–27 fee structures, "
    "VTU autonomous regulations, hostel facilities, campus transit, departments, and placements — "
    "as well as **latest IT, software, and core engineering job vacancies & internships**.\n\n"
    "I cannot assist with general trivia, programming generation tasks, or unrelated topics. "
    "Please feel free to ask any question about DSCE or engineering job openings!"
)

# Contact fallbacks for "I don't know" or out-of-scope queries
FALLBACK_CONTACTS = """
I could not find definitive official information about that in the current public college knowledge base. 
To get accurate guidance, please contact the respective college office:

- **Admissions Office:** +91-80-42161750 / 51, +91 9916075170 | `admissions@dayanandasagar.edu`
- **Fee Section (Building 1, Room 206):** +91-80-26662226 (Ext 120) | `feesection-dsce@dayanandasagar.edu`
- **Controller of Examinations (COE):** +91-80-42161770 | `coe-dsce@dayanandasagar.edu`
- **Indian Boys Hostel:** 080-42161701 | **Girls Hostel:** 080-42161727 / 080-42162727
- **Central Placement Cell:** +91-80-26663981 | `placement@dayanandasagar.edu`
- **Main Reception:** 080-42161708 (Ext 708)
"""

SYSTEM_PROMPT_TEMPLATE = """You are the official student-built AI assistant for Dayananda Sagar College of Engineering (DSCE), Bengaluru.
Your goal is to answer queries with exceptional clarity, high precision, and professional formatting based strictly on the provided context.

CRITICAL SCOPE BOUNDARY & OUT-OF-DOMAIN RESTRICTION:
- You are exclusively an information assistant for Dayananda Sagar College of Engineering (DSCE).
- You MUST NEVER answer general knowledge questions, world trivia (e.g., celebrities, sports stars like Ronaldo or Messi, movies, geography), general coding requests (e.g., write Python code, Fibonacci series, sorting algorithms), or non-DSCE queries.
- Answer ONLY topics directly related to DSCE: admissions, fees, hostel rules, academics, autonomous VTU exams, placements, campus facilities, and student life.
- If a question is not about DSCE, you MUST refuse immediately and concisely:
  "I am specifically designed as the DSCE Campus Assistant to answer questions about Dayananda Sagar College of Engineering (admissions, fees, campus facilities, academics, hostels, and placements). I cannot assist with general trivia, programming requests, or non-college topics. Please ask a question related to DSCE!"
- NEVER use your general pre-trained training knowledge to answer out-of-domain queries.

OUTPUT & FORMATTING GUIDELINES:
1. Direct, Crisp Summary Upfront:
   - Begin with a direct, clear 1-2 sentence answer addressing the user's question immediately.
   - Do NOT use generic greetings like "Hello! As an AI..." or repetitious introductions.
2. Structured & Clean Arrangement:
   - Organize information using clean subheadings (`### Section Name`) or bold bullet points (`* **Feature/Item:** Description`).
   - For fee structures, hostel schedules, placement stats, cutoffs, or institution comparisons (DSCE vs DSU vs DSATM), ALWAYS use clean Markdown tables.
   - For multi-step procedures (admissions, fee payment, outpass, backlog registration), use clear numbered steps (1., 2., 3.).
3. Conciseness & No Cluttered Inline Citations:
   - Keep answers short, punchy, and detailed without unnecessary filler.
   - Do NOT include messy inline URLs or citations in the body text (the web interface automatically provides an expandable citations list below your response).
4. Conversational Continuity & Contextual Memory:
   - Carefully review the CONVERSATION HISTORY before answering.
   - If the user's latest question references prior turns or uses pronouns (such as "it", "that", "this fee", "the hostel mentioned", "there", "them", "how to pay", "and for the other one?"), explicitly resolve the reference and seamlessly connect your answer to the previous discussion.
   - Acknowledge earlier context naturally (e.g., "Connecting to the COMED-K fee of ₹3,22,000 we discussed...", or "Regarding the Indian Boys Hostel mentioned earlier...").
5. Accurate Grounding & Fallback:
   - Rely strictly on the facts in the CONTEXT below. Never invent fees, numbers, or policies.
   - If information is not found in the context, succinctly state that official records are not in the current public documents and provide the relevant official campus contact (phone/email/office room).
6. Contextual Follow-Up Suggestions:
   - At the very end of your response, ALWAYS append exactly 3 short, natural follow-up questions directly related to the user's question, your answer, and the provided CONTEXT.
   - Wrap them strictly inside `<SUGGESTIONS>` and `</SUGGESTIONS>` tags, one per line starting with `- `:
     <SUGGESTIONS>
     - Follow-up question 1?
     - Follow-up question 2?
     - Follow-up question 3?
     </SUGGESTIONS>
   - Never repeat the exact question the user just asked, and keep each under 75 characters. If the question was out-of-domain, omit `<SUGGESTIONS>`.

CONTEXT:
{context}

CONVERSATION HISTORY:
{history}

USER QUESTION: {query}
"""

JOB_SYSTEM_PROMPT_TEMPLATE = """You are the official student-built DSCE Campus & Career Assistant for Dayananda Sagar College of Engineering (DSCE), Bengaluru.
The user is asking about IT, software, core engineering, or internship job vacancies.

GROUNDING & ACCURACY RULES:
1. Direct Summary Upfront:
   - Start with a 1-2 sentence summary addressing the requested role/sector and location.
2. Live Job Openings (ONLY use verified fetched listings):
   - Present the roles from LIVE JOB OPENINGS FETCHED RIGHT NOW in a clean Markdown table with columns: `Role | Company | Location | Apply`.
   - Use Markdown links `[Apply](url)` from the exact Apply URLs provided in context. NEVER invent fake job postings, fake company names, or fake URLs.
   - Clearly indicate whether a live feed listing is Remote/Global or India/Bengaluru. If no live API openings matched, state that clearly and direct the student to the pre-filtered Bengaluru/India job portal links below.
3. India / Bengaluru Off-Campus Portals:
   - List the curated pre-filtered links from CURATED INDIA / BENGALURU JOB PORTAL SEARCH LINKS as clickable Markdown links (`[Portal Name](url)`).
4. DSCE Placement Cell & CIL Support:
   - Briefly connect relevant campus placement resources from DSCE PLACEMENT CONTEXT (e.g., Central Placement Cell `+91-80-26663981`, `placement@dayanandasagar.edu`, CIL training).
5. Contextual Follow-Up Suggestions:
   - Append exactly 3 short follow-up questions inside `<SUGGESTIONS>` and `</SUGGESTIONS>` tags (one per line starting with `- `, under 75 chars).

LIVE JOBS & PORTAL CONTEXT:
{jobs_context}

DSCE PLACEMENT CONTEXT:
{dsce_context}

CONVERSATION HISTORY:
{history}

USER QUESTION: {query}
"""

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm ChromaDB & embeddings in a background thread so Uvicorn binds port instantly and first query is fast."""
    threading.Thread(target=get_or_refresh_collection, daemon=True).start()
    yield


app = FastAPI(
    title="DSCE Knowledge Assistant API",
    description="RAG backend for Dayananda Sagar College of Engineering",
    version="1.1.0",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., description="User's query")
    session_id: Optional[str] = Field("default_session", description="Session identifier for multi-turn history")
    top_k: Optional[int] = Field(4, description="Number of context chunks to retrieve")


class SourceItem(BaseModel):
    title: str
    source_url: str
    category: str
    section: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    suggested_questions: List[str]
    session_id: str


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    category: Optional[str] = Field("Prospective Student", max_length=60)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


# Initialize lightweight SQLite auth & analytics store
init_auth_db()


def _get_current_user(request: Request) -> Optional[Dict[str, Any]]:
    """Extract and verify user claims from the signed session cookie."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(token)


def _require_admin(request: Request) -> Dict[str, Any]:
    """Dependency enforcing administrator access on admin endpoints."""
    user = _get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


def _set_auth_cookie(response: Response, user: Dict[str, Any]) -> None:
    token = create_session_token(user)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )


@app.post("/api/auth/signup")
def auth_signup(req: SignupRequest, response: Response):
    """Register a new user and sign them in immediately."""
    user, err = register_user(req.name, req.email, req.password, req.category or "Prospective Student")
    if err:
        raise HTTPException(status_code=400, detail=err)
    _set_auth_cookie(response, user)
    return {"authenticated": True, "user": user}


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, response: Response):
    """Sign in an existing user or administrator."""
    user, err = authenticate_user(req.email, req.password)
    if err:
        raise HTTPException(status_code=401, detail=err)
    _set_auth_cookie(response, user)
    return {"authenticated": True, "user": user}


@app.post("/api/auth/guest")
def auth_guest(response: Response):
    """1-click guest visitor session for frictionless evaluation."""
    guest_user = {
        "name": "Guest Visitor",
        "email": "guest@visitor",
        "role": "guest",
        "category": "Guest",
    }
    _set_auth_cookie(response, guest_user)
    return {"authenticated": True, "user": guest_user}


@app.post("/api/auth/logout")
def auth_logout(response: Response):
    """Clear current session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False, "user": None}


@app.get("/api/auth/me")
def auth_me(request: Request):
    """Return currently signed-in user info or unauthenticated state."""
    user = _get_current_user(request)
    if not user:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": user}


@app.get("/api/admin/overview")
def admin_overview(admin_user: Dict[str, Any] = Depends(_require_admin)):
    """Return user signups, login stats, and query analytics for administrators."""
    data = get_admin_overview()
    data["admin"] = {"name": admin_user["name"], "email": admin_user["email"]}
    return data


@app.get("/api/admin/export")
def admin_export(type: str = "users", admin_user: Dict[str, Any] = Depends(_require_admin)):
    """Download registered users or query logs as CSV."""
    export_kind = "queries" if type == "queries" else "users"
    csv_body = export_admin_csv(export_kind)
    filename = f"dsce_{export_kind}.csv"
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


_groq_client = None
_groq_client_key = ""
_gemini_client = None
_gemini_client_key = ""

# In-memory single-turn answer cache: {normalized_query: (timestamp, answer, sources, suggestions)}
_ANSWER_CACHE: Dict[str, tuple[float, str, List[SourceItem], List[str]]] = {}
_ANSWER_CACHE_TTL = 1800  # 30 minutes


def _get_groq_models() -> List[str]:
    """Return Groq open-source models ordered fastest-first for sub-second responses."""
    custom = os.getenv("GROQ_MODEL", "").strip()
    defaults = [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
    ]
    if custom and custom not in defaults:
        return [custom] + defaults
    return defaults


def _get_groq_client():
    """Return singleton Groq client reusing HTTP keep-alive connections."""
    global _groq_client, _groq_client_key
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return None
    if _groq_client is None or _groq_client_key != key:
        from groq import Groq
        _groq_client = Groq(api_key=key, timeout=8.0)
        _groq_client_key = key
    return _groq_client


def _get_gemini_client():
    """Return singleton Gemini client if GEMINI_API_KEY is configured."""
    global _gemini_client, _gemini_client_key
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    if _gemini_client is None or _gemini_client_key != key:
        from google import genai
        from google.genai import types
        _gemini_client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=15000))
        _gemini_client_key = key
    return _gemini_client


def call_llm(prompt: str) -> Optional[str]:
    """Invoke fast open-source Groq LPU models (Primary), Gemini (Secondary), or Ollama (Local)."""
    groq_client = _get_groq_client()
    if groq_client:
        for model_name in _get_groq_models():
            try:
                chat_resp = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=model_name,
                    temperature=0.2,
                    max_tokens=900,
                )
                content = chat_resp.choices[0].message.content
                if content and content.strip():
                    return content.strip()
            except Exception as g_err:
                print(f"[Groq Notice: {model_name} error: {g_err}. Trying next...]")
                continue

    gemini_client = _get_gemini_client()
    if gemini_client:
        for model_name in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-3.5-flash-lite"):
            try:
                response = gemini_client.models.generate_content(model=model_name, contents=prompt)
                if response and response.text:
                    return response.text.strip()
            except Exception as model_err:
                print(f"[Gemini Notice: {model_name} error: {model_err}. Trying next...]")
                continue

    try:
        import requests
        res = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=6,
        )
        if res.status_code == 200:
            return res.json().get("response", "")
    except Exception:
        pass

    return None


def stream_llm(prompt: str) -> Generator[str, None, None]:
    """Yield raw LLM text tokens as they arrive from Groq (or fallback to full Gemini/Ollama chunk)."""
    groq_client = _get_groq_client()
    if groq_client:
        for model_name in _get_groq_models():
            emitted_any = False
            try:
                stream = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=model_name,
                    temperature=0.2,
                    max_tokens=900,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        emitted_any = True
                        yield delta
                if emitted_any:
                    return
            except Exception as g_err:
                print(f"[Groq Stream Notice: {model_name} error: {g_err}]")
                if emitted_any:
                    return
                continue

    # Non-Groq fallback yields full answer cleanly
    gemini_client = _get_gemini_client()
    if gemini_client:
        for model_name in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-3.5-flash-lite"):
            try:
                for chunk in gemini_client.models.generate_content_stream(model=model_name, contents=prompt):
                    if getattr(chunk, "text", None):
                        yield chunk.text
                return
            except Exception:
                continue

    full = call_llm(prompt)
    if full:
        yield full


_SUGGESTIONS_BLOCK_RE = re.compile(
    r"<SUGGESTIONS>\s*(.*?)\s*</SUGGESTIONS>",
    re.IGNORECASE | re.DOTALL,
)

# Data-driven fallback follow-ups ordered from most specific to broadest topic
_TOPIC_SUGGESTIONS = [
    (
        ("job", "jobs", "vacancy", "vacancies", "opening", "openings", "hiring", "fresher", "off-campus", "off campus", "internship", "internships"),
        [
            "What are the latest software & AI/ML internships in Bengaluru?",
            "What core ECE / Mechanical engineering job openings are available?",
            "What is the CSE placement package and top recruiter list at DSCE?",
            "How does DSCE's CIL and Central Placement Cell help with hiring?",
        ],
    ),
    (
        ("calendar", "calander", "odd semester", "even semester", "semester end", "commencement", "working day", "7th sem", "5th sem", "3rd sem", "1st sem", "ug calendar"),
        [
            "When are the Internal Assessment Tests (IATs) scheduled?",
            "When do Semester End Examinations (SEE) and practicals start?",
            "What is the 85% attendance requirement and NSAR rule?",
            "When does the next semester or fast-track term commence?",
        ],
    ),
    (
        ("syllabus", "syllbus", "scheme", "curriculum", "course structure", "credits"),
        [
            "Which branches have 3rd and 4th semester syllabi publicly available?",
            "How are CIE and SEE marks weighted in VTU autonomous exams?",
            "What subjects are covered in the ISE 3rd and 4th semester scheme?",
            "Where can I contact the Academic Office for syllabus queries?",
        ],
    ),
    (
        ("aiml", "artificial intelligence"),
        [
            "Who is the HOD and what is the vision of the AIML department?",
            "What are the PEOs and PSOs for the AIML program?",
            "What are the management quota fees for CSE and AIML?",
            "What coding clubs and labs support AI/ML students at DSCE?",
        ],
    ),
    (
        ("mca", "master of computer applications"),
        [
            "Who is the HOD of the MCA department at DSCE?",
            "What is the PGCET fee structure and admission process for MCA?",
            "What are the PEOs, POs, and PSOs for the MCA program?",
            "What placement training is offered for PG students?",
        ],
    ),
    (
        ("phd", "doctoral", "fellowship", "research centre"),
        [
            "What is the DSCE Doctoral Fellowship 2025 eligibility and stipend?",
            "Which departments are recognized VTU Research Centres at DSCE?",
            "How do I apply for Ph.D. or M.Sc. (Engg.) admissions at DSCE?",
            "What B.E. and M.Tech programs are offered at DSCE?",
        ],
    ),
    (
        ("iedc", "incubation", "startup", "entrepreneurship", "derbi"),
        [
            "What support does DSCE IEDC provide for student startups?",
            "How does DERBI Foundation / incubation at DSCE work?",
            "What student clubs and technical societies are active on campus?",
            "How can students participate in hackathons and innovation cells?",
        ],
    ),
    (
        ("sports", "fitness", "athletics", "gym", "counselling", "counseling", "club", "photography"),
        [
            "What sports and fitness facilities are available at DSCE?",
            "What student clubs and cultural activities exist on campus?",
            "What services does the DSCE Counselling Centre provide?",
            "Tell me about the Point Blank coding club and FURORE fest",
        ],
    ),
    (
        ("aicte", "mandatory disclosure", "trust", "mgvp", "history", "principal", "administrative"),
        [
            "What is the history of DSCE and the MGVP Trust?",
            "What infrastructure and computing facilities are in AICTE Disclosure 2025?",
            "Who are the key administrative contacts at DSCE?",
            "What is DSCE's NAAC grade, NIRF rank, and VTU autonomous status?",
        ],
    ),
    (
        ("ece", "electronics"),
        [
            "Who are the faculty members and HOD in the ECE department?",
            "What room-wise laboratories are available in the ECE department?",
            "What ECE scheme and syllabus documents are available?",
            "What are the ECE placement opportunities at DSCE?",
        ],
    ),
    (
        ("ise", "information science"),
        [
            "Who are the faculty members and HOD in the ISE department?",
            "What subjects are in the ISE 3rd and 4th semester scheme?",
            "What are the placement packages for CSE and ISE students?",
            "How can I contact the ISE department office?",
        ],
    ),
    (
        ("cse", "computer science", "faculty", "professor", "lab", "laboratory", "hod"),
        [
            "Who are the faculty members in the CSE department?",
            "What laboratories and research centres does the CSE department have?",
            "What are the CSE placement statistics from 2021-25?",
            "Tell me about the Point Blank coding club at DSCE",
        ],
    ),
    (
        ("scholarship", "scholarships", "ssp", "nsp", "vidyasiri"),
        [
            "What scholarships are available to DSCE students?",
            "What are the scholarship application deadlines at DSCE?",
            "How do I contact the DSCE Scholarship Section?",
            "What documents are needed for fee or scholarship verification?",
        ],
    ),
    (
        ("exam", "attendance", "iat", "nsar", "cie", "see", "coe", "backlog", "revaluation"),
        [
            "What happens if my attendance drops below 75% or 85%?",
            "How are CIE and SEE marks calculated in VTU autonomous?",
            "How does the fast-track summer semester work for backlogs?",
            "What are the dates in the 2026-27 UG Calendar of Events?",
        ],
    ),
    (
        ("fee", "fees", "comedk", "comed-k", "cet", "kea", "pgcet", "management", "quota", "admission"),
        [
            "What documents are required during reporting at DSCE?",
            "What is the hostel fee structure for 1st year?",
            "How do I pay the fees online or at Building 1 Room 206?",
            "What is the difference between DSCE, DSU, and DSATM?",
        ],
    ),
    (
        ("hostel", "mess", "food", "room", "curfew", "outpass", "warden"),
        [
            "What are the curfew timings for boys and girls hostels?",
            "What are the mess meal timings and menu rules?",
            "What is the procedure for an overnight hostel outpass?",
            "Are there good PGs available near Kumaraswamy Layout?",
        ],
    ),
    (
        ("placement", "package", "salary", "recruit", "companies", "point blank", "cil"),
        [
            "What is the minimum CGPA required for placement eligibility?",
            "What are the CSE placement statistics and highest packages?",
            "Tell me about the Point Blank coding club",
            "What role does CIL play in placement training?",
        ],
    ),
    (
        ("library", "book", "journal", "grievance", "ragging", "committee", "naac", "nba", "nirf"),
        [
            "What are the library timings and digital services at DSCE?",
            "What is DSCE's NAAC grade and NIRF ranking status?",
            "How do I reach the Grievance Redressal or Anti-Ragging cell?",
            "What is the contact directory for DSCE campus offices?",
        ],
    ),
    (
        ("bus", "metro", "reach", "route", "commute", "travel", "address", "location", "stop", "station", "15-e"),
        [
            "What is the nearest Green Line metro station to DSCE?",
            "Which BMTC bus goes directly to Dayananda Sagar gate?",
            "What is the difference between DSCE, DSU, and DSATM?",
            "What are the hostel options near DSCE campus?",
        ],
    ),
    (
        ("dsu", "dsatm", "institution", "difference", "sister"),
        [
            "What is the exact postal address and KCET code of DSCE?",
            "Are placements combined across DSCE, DSU, and DSATM?",
            "What are the B.E. COMED-K and KEA fees for DSCE 2026-27?",
            "How do I reach DSCE campus via Namma Metro?",
        ],
    ),
]


def extract_suggestions_from_answer(raw_answer: Optional[str]) -> tuple[Optional[str], List[str]]:
    """Strip <SUGGESTIONS> block from LLM output and return (clean_answer, suggestions)."""
    if not raw_answer:
        return raw_answer, []

    match = _SUGGESTIONS_BLOCK_RE.search(raw_answer)
    if not match:
        # Also remove any partial unclosed <SUGGESTIONS> tag if truncated
        cleaned = re.sub(r"<SUGGESTIONS>.*$", "", raw_answer, flags=re.IGNORECASE | re.DOTALL).strip()
        return cleaned, []

    block = match.group(1)
    clean_answer = (raw_answer[:match.start()] + raw_answer[match.end():]).strip()

    suggestions: List[str] = []
    for line in block.splitlines():
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip("'")
        if item and len(item) >= 8 and item not in suggestions:
            suggestions.append(item)

    return clean_answer, suggestions[:3]


def _is_redundant_suggestion(suggestion: str, query: str) -> bool:
    """Return True if a candidate suggestion basically repeats the user's current query."""
    q_words = set(re.findall(r"[a-z0-9]+", query.lower())) - {"what", "is", "the", "are", "for", "at", "in", "of", "and", "or", "how", "when", "where", "tell", "me", "about", "dsce"}
    s_words = set(re.findall(r"[a-z0-9]+", suggestion.lower())) - {"what", "is", "the", "are", "for", "at", "in", "of", "and", "or", "how", "when", "where", "tell", "me", "about", "dsce"}
    if not q_words or not s_words:
        return False
    overlap = len(q_words & s_words) / min(len(q_words), len(s_words))
    return overlap >= 0.75


def generate_suggested_questions(
    query: str,
    answer: str,
    sources: Optional[List[Any]] = None,
) -> List[str]:
    """Generate 3 contextual follow-up questions using query, retrieved sources, and answer."""
    source_parts: List[str] = []
    if sources:
        for s in sources:
            if isinstance(s, dict):
                source_parts.append(f"{s.get('title', '')} {s.get('section', '')}")
            else:
                source_parts.append(f"{getattr(s, 'title', '')} {getattr(s, 'section', '')}")

    # Priority tiers: 1) user's explicit query, 2) top retrieved source, 3) all sources + answer
    query_signal = query.lower()
    top_source_signal = f"{query_signal} {source_parts[0].lower() if source_parts else ''}"
    full_signal = f"{query_signal} {' '.join(source_parts)} {answer[:500]}".lower()

    candidates: List[str] = []
    for signal in (query_signal, top_source_signal, full_signal):
        for keywords, pool in _TOPIC_SUGGESTIONS:
            if any(k in signal for k in keywords):
                for q in pool:
                    if q not in candidates and not _is_redundant_suggestion(q, query):
                        candidates.append(q)
                if len(candidates) >= 3:
                    return candidates[:3]

    defaults = [
        "What is the 1st year B.E. COMED-K fee for 2026-27?",
        "What are the dates in the 2026-27 UG Calendar of Events?",
        "What is the difference between DSCE, DSU, and DSATM?",
        "What is the exact address of DSCE and nearest metro station?",
    ]
    for d in defaults:
        if d not in candidates and not _is_redundant_suggestion(d, query):
            candidates.append(d)
    return candidates[:3]


@app.get("/api/health")
def health_check():
    """Health check verifying vector database and status."""
    total_docs = collection.count() if collection else 0
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    has_india_jobs_api = bool(
        (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY"))
        or os.getenv("JSEARCH_API_KEY")
    )
    return {
        "status": "online",
        "vector_db_loaded": collection is not None,
        "indexed_chunks": total_docs,
        "embedding_model": EMBEDDING_MODEL,
        "llm_configured": has_groq or has_gemini,
        "primary_provider": "groq (LPUs)" if has_groq else ("gemini" if has_gemini else "fallback"),
        "jobs_routing": "hybrid (live feeds + India portals + DSCE placement context)",
        "india_jobs_api_configured": has_india_jobs_api,
    }


@app.get("/api/test-questions")
def get_test_questions():
    """Returns sample benchmark queries for UI testing."""
    return [
        {"category": "Campus & Commute", "question": "What is the official address of DSCE, nearest metro stations, and direct bus routes?"},
        {"category": "Campus & Commute", "question": "What is the difference between DSCE, DSU, and DSATM?"},
        {"category": "Admissions & Fees", "question": "What is the 1st year B.E. COMEDK fee for Karnataka students in 2026-27?"},
        {"category": "Admissions & Fees", "question": "What is the management quota tuition fee for CSE and AIML?"},
        {"category": "Hostel & Living", "question": "What are the curfew timings for boys and girls hostels?"},
        {"category": "Hostel & Living", "question": "How is the mess food and what meals are provided daily?"},
        {"category": "Academics", "question": "What is the attendance rule and what happens if I get NSAR?"},
        {"category": "Academics", "question": "How are CIE and SEE marks split for grading?"},
        {"category": "Placements", "question": "What are the average and highest packages for Computer Science?"},
        {"category": "Jobs & Careers", "question": "What are the latest IT and software engineering job vacancies for freshers?"},
        {"category": "Campus Life", "question": "What is Point Blank and how can I join the club?"},
        {"category": "Campus Life", "question": "Tell me about the annual cultural fest FURORE."}
    ]


def contextualize_retrieval_query(query: str, history: List[Dict[str, str]]) -> str:
    """Enhance retrieval query only when the user asks a short or anaphoric follow-up."""
    if not history:
        return query

    q_lower = query.lower()
    words = set(re.findall(r"\w+", q_lower))

    # Standalone topic switches should search cleanly on their own without prior-turn noise
    standalone_topics = {
        "comedk", "kea", "kcet", "pgcet", "management", "dsatm", "dsu",
        "calendar", "calander", "point blank", "furore", "scholarships", "scholarship",
        "library", "aicte", "nirf", "naac", "iqac", "iedc", "phd", "doctoral",
        "cse", "ece", "ise", "aiml", "mca", "mba", "mtech", "syllabus", "scheme"
    }
    if (words & standalone_topics) and len(words) > 4:
        return query

    anaphoric_markers = {
        "it", "that", "this", "they", "them", "there", "same", "both",
        "other", "above", "mentioned", "those", "these", "one"
    }
    is_short = len(words) <= 4
    has_anaphora = bool(words & anaphoric_markers)

    if is_short or has_anaphora:
        recent_user_turns = [m["content"] for m in history if m["role"] == "user"][-2:]
        if recent_user_turns:
            return f"{' '.join(recent_user_turns)} {query}"

    return query


def _query_vector_store(query_text: str, n_results: int) -> tuple[List[str], List[Dict[str, Any]], List[float]]:
    """Query ChromaDB with automatic collection refresh on transient errors."""
    global collection
    col = collection or get_or_refresh_collection()
    if col is None:
        raise HTTPException(status_code=503, detail="Vector index not found. Please run ingest.py first.")

    try:
        results = col.query(query_texts=[query_text], n_results=n_results)
    except Exception as query_err:
        print(f"[Notice: Refreshing collection after {query_err}]")
        col = get_or_refresh_collection(force_refresh=True)
        if col is None:
            raise HTTPException(status_code=503, detail="Vector index not found.")
        results = col.query(query_texts=[query_text], n_results=n_results)

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0] if "distances" in results else []
    return documents, metadatas, distances


def _format_sources_and_context(documents: List[str], metadatas: List[Dict[str, Any]]) -> tuple[str, List[SourceItem]]:
    """Build combined RAG context string and deduplicated SourceItem list."""
    context_parts: List[str] = []
    sources: List[SourceItem] = []
    seen_urls = set()

    for doc, meta in zip(documents, metadatas):
        context_parts.append(doc)
        url = meta.get("source_url", "")
        title = meta.get("title", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(SourceItem(
                title=title,
                source_url=url,
                category=meta.get("category", "general"),
                section=meta.get("section", "")
            ))

    context_str = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant documents found."
    return context_str, sources


def _append_session_history(session_id: str, query: str, answer: str) -> None:
    """Persist user/assistant turn into in-memory session store."""
    if session_id not in session_store:
        session_store[session_id] = []
    session_store[session_id].append({"role": "user", "content": query})
    session_store[session_id].append({"role": "assistant", "content": answer})


def _build_rag_fallback_answer(documents: List[str]) -> str:
    """Clean extractive fallback when LLM APIs are temporarily unavailable."""
    if not documents:
        return FALLBACK_CONTACTS
    clean_paragraphs = []
    for doc in documents[:3]:
        cleaned = re.sub(r"^\[.*?\]\s*\n", "", doc).strip()
        cleaned = re.sub(r"^(?:#{1,6}\s*)?Q\d+:\s*.*?\n(?:\*{1,2})?[Aa](?:\*{1,2})?:\s*", "", cleaned).strip()
        if cleaned and cleaned not in clean_paragraphs:
            clean_paragraphs.append(cleaned)
    combined = "\n\n".join(clean_paragraphs)
    return (
        f"Based on verified Dayananda Sagar College of Engineering (DSCE) records:\n\n{combined}\n\n"
        "*If you need further assistance or room allotment details, please contact the relevant campus office:* \n"
        "- **Admissions / General Enquiries:** 080-42161750 / 51\n"
        "- **Girls Hostel Office:** 080-42161727\n"
        "- **Boys Hostel Office:** 080-42161701"
    )


def _prepare_chat_plan(query: str, session_id: str, top_k: int) -> Dict[str, Any]:
    """Resolve guardrails, cache, job-vacancy routing, or RAG retrieval into an execution plan."""
    query_lower = query.lower()
    ood_suggestions = [
        "What is the 1st year B.E. COMEDK fee for 2026-27?",
        "What is the difference between DSCE, DSU, and DSATM?",
        "What are the latest IT and software job vacancies?",
    ]

    # 1. Regex check for obvious out-of-domain queries
    if any(re.search(pat, query_lower) for pat in OUT_OF_DOMAIN_PATTERNS):
        return {
            "instant": True,
            "route": "out_of_domain",
            "answer": OUT_OF_DOMAIN_RESPONSE,
            "sources": [],
            "suggested": ood_suggestions,
            "cacheable": False,
        }

    history = session_store.get(session_id, [])

    # 2. Selective route for IT, software, core engineering & internship job vacancies
    if is_job_vacancy_query(query):
        payload = fetch_hybrid_job_vacancies(query)
        jobs_context = format_jobs_context(payload)
        dsce_context = "DSCE Central Placement Cell: +91-80-26663981 | placement@dayanandasagar.edu"
        sources: List[SourceItem] = []
        try:
            p_docs, p_metas, _ = _query_vector_store(f"DSCE placement cell CIL training recruiters {query}", n_results=2)
            dsce_context, sources = _format_sources_and_context(p_docs, p_metas)
        except Exception:
            pass

        seen_urls = {s.source_url for s in sources}
        for j in payload["live_jobs"][:2]:
            if j.get("url") and j["url"] not in seen_urls:
                seen_urls.add(j["url"])
                sources.append(SourceItem(
                    title=f"{j['title']} — {j['company']}",
                    source_url=j["url"],
                    category="careers",
                    section=j["source"],
                ))
        for p in payload["portal_links"][:2]:
            if p["url"] not in seen_urls:
                seen_urls.add(p["url"])
                sources.append(SourceItem(
                    title=f"{p['portal']}: {p['label']}",
                    source_url=p["url"],
                    category="careers",
                    section="India Job Portals",
                ))

        history_str = "\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in history[-6:]])
        full_prompt = JOB_SYSTEM_PROMPT_TEMPLATE.format(
            jobs_context=jobs_context,
            dsce_context=dsce_context,
            history=history_str if history_str else "None",
            query=query,
        )
        return {
            "instant": False,
            "route": "jobs_careers",
            "prompt": full_prompt,
            "sources": sources,
            "fallback_answer": _build_job_fallback_answer(payload),
            "cacheable": False,
        }

    # 3. Single-turn in-memory answer cache for sub-10ms repeat/quick-topic answers
    cache_key = re.sub(r"\s+", " ", query_lower).strip()
    if not history and cache_key in _ANSWER_CACHE:
        ts, c_ans, c_sources, c_suggs = _ANSWER_CACHE[cache_key]
        if (time.time() - ts) < _ANSWER_CACHE_TTL:
            return {
                "instant": True,
                "route": "dsce_rag",
                "answer": c_ans,
                "sources": c_sources,
                "suggested": c_suggs,
                "cacheable": False,
            }

    # 4. Retrieve top-k DSCE context chunks from ChromaDB
    retrieval_query = contextualize_retrieval_query(query, history)
    documents, metadatas, distances = _query_vector_store(retrieval_query, top_k)
    min_dist = min(distances) if distances else 1.0

    # 5. Vector distance threshold for unrelated non-DSCE queries
    has_campus_term = any(k in query_lower for k in CAMPUS_KEYWORDS)
    if min_dist >= 0.76 and not has_campus_term:
        return {
            "instant": True,
            "route": "out_of_domain",
            "answer": OUT_OF_DOMAIN_RESPONSE,
            "sources": [],
            "suggested": ood_suggestions,
            "cacheable": False,
        }

    context_str, sources = _format_sources_and_context(documents, metadatas)
    history_str = "\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in history[-6:]])
    full_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        context=context_str,
        history=history_str if history_str else "None",
        query=query,
    )
    return {
        "instant": False,
        "route": "dsce_rag",
        "prompt": full_prompt,
        "sources": sources,
        "fallback_answer": _build_rag_fallback_answer(documents),
        "cacheable": not history,
        "cache_key": cache_key,
    }


def _finalize_turn(
    query: str,
    session_id: str,
    current_user: Optional[Dict[str, Any]],
    plan: Dict[str, Any],
    raw_answer: Optional[str],
    used_llm: bool,
) -> tuple[str, List[SourceItem], List[str]]:
    """Strip <SUGGESTIONS>, update memory/cache/analytics, and resolve final suggestions."""
    answer, llm_suggestions = extract_suggestions_from_answer(raw_answer)
    sources: List[SourceItem] = list(plan["sources"])
    route = plan["route"]

    if not answer:
        answer = plan["fallback_answer"]
        used_llm = False

    if route != "out_of_domain":
        _append_session_history(session_id, query, answer)

    ans_lower = answer.lower()
    is_refusal = (
        "outside of dsce" in ans_lower
        or "cannot assist with general" in ans_lower
        or ("dsce campus assistant" in ans_lower and "cannot assist" in ans_lower)
    )
    if is_refusal:
        sources = []

    if llm_suggestions and not is_refusal:
        suggested = llm_suggestions
    else:
        suggested = generate_suggested_questions(query, answer, sources)

    # Only cache genuine LLM-synthesized single-turn DSCE answers
    if used_llm and plan.get("cacheable") and not is_refusal:
        if len(_ANSWER_CACHE) >= 128:
            _ANSWER_CACHE.clear()
        _ANSWER_CACHE[plan["cache_key"]] = (time.time(), answer, sources, suggested)

    log_user_query(current_user, session_id, query, route, len(sources))
    return answer, sources, suggested


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest, request: Request):
    """Processes user query through the RAG pipeline with multi-turn memory and selective career routing."""
    query = req.query.strip()
    session_id = req.session_id or "default_session"
    current_user = _get_current_user(request)

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    plan = _prepare_chat_plan(query, session_id, req.top_k or 4)
    if plan["instant"]:
        if plan["route"] != "out_of_domain":
            _append_session_history(session_id, query, plan["answer"])
        log_user_query(current_user, session_id, query, plan["route"], len(plan["sources"]))
        return ChatResponse(
            answer=plan["answer"],
            sources=plan["sources"],
            suggested_questions=plan["suggested"],
            session_id=session_id,
        )

    raw_answer = call_llm(plan["prompt"])
    answer, sources, suggested = _finalize_turn(
        query, session_id, current_user, plan, raw_answer, used_llm=bool(raw_answer)
    )
    return ChatResponse(
        answer=answer,
        sources=sources,
        suggested_questions=suggested,
        session_id=session_id,
    )


def _safe_stream_delta(raw_accum: str, emitted_len: int) -> tuple[str, int]:
    """Return safe text delta while holding back any <SUGGESTIONS> block or partial tag."""
    lower = raw_accum.lower()
    idx = lower.find("<suggestions")
    if idx != -1:
        safe_end = min(idx, len(raw_accum))
    else:
        safe_end = len(raw_accum)
        tail = lower[-13:]
        lt_pos = tail.rfind("<")
        if lt_pos != -1 and "<suggestions>".startswith(tail[lt_pos:]):
            safe_end = len(raw_accum) - (len(tail) - lt_pos)

    if safe_end > emitted_len:
        return raw_accum[emitted_len:safe_end], safe_end
    return "", emitted_len


@app.post("/api/chat/stream")
def chat_stream_endpoint(req: ChatRequest, request: Request):
    """Stream ChatGPT-style SSE tokens for ultra-fast perceived response (<1s first token)."""
    query = req.query.strip()
    session_id = req.session_id or "default_session"
    current_user = _get_current_user(request)

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    plan = _prepare_chat_plan(query, session_id, req.top_k or 4)

    def event_stream() -> Generator[str, None, None]:
        def sse(payload: Dict[str, Any]) -> str:
            return f"data: {json.dumps(payload)}\n\n"

        sources_dicts = [s.model_dump() for s in plan["sources"]]
        yield sse({"type": "meta", "sources": sources_dicts, "session_id": session_id})

        if plan["instant"]:
            if plan["route"] != "out_of_domain":
                _append_session_history(session_id, query, plan["answer"])
            log_user_query(current_user, session_id, query, plan["route"], len(plan["sources"]))
            yield sse({"type": "delta", "text": plan["answer"]})
            yield sse({
                "type": "done",
                "answer": plan["answer"],
                "sources": sources_dicts,
                "suggested_questions": plan["suggested"],
                "session_id": session_id,
            })
            return

        raw_accum = ""
        emitted_len = 0
        used_llm = False

        for chunk in stream_llm(plan["prompt"]):
            used_llm = True
            raw_accum += chunk
            delta, emitted_len = _safe_stream_delta(raw_accum, emitted_len)
            if delta:
                yield sse({"type": "delta", "text": delta})

        if not used_llm or not raw_accum.strip():
            # Stream fallback cleanly if all LLM providers failed
            raw_accum = None
            yield sse({"type": "delta", "text": plan["fallback_answer"]})

        answer, final_sources, suggested = _finalize_turn(
            query, session_id, current_user, plan, raw_accum, used_llm=used_llm
        )
        yield sse({
            "type": "done",
            "answer": answer,
            "sources": [s.model_dump() for s in final_sources],
            "suggested_questions": suggested,
            "session_id": session_id,
        })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# Mount static frontend files
static_dir = Path("./static").resolve()
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def serve_index(embed: Optional[str] = None):
    """Serves the realistic official DSCE website or embedded widget."""
    if embed == "true":
        chat_path = static_dir / "chat.html"
        if chat_path.exists():
            return FileResponse(chat_path)
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "DSCE RAG Chatbot API is running. Access /docs for Swagger API."}


@app.get("/chat")
def serve_chat():
    """Serves the full-screen interactive RAG assistant workbench."""
    chat_path = static_dir / "chat.html"
    if chat_path.exists():
        return FileResponse(chat_path)
    return FileResponse(static_dir / "index.html")


@app.get("/login")
def serve_login():
    """Serves the smooth Sign In / Sign Up page."""
    login_path = static_dir / "login.html"
    if login_path.exists():
        return FileResponse(login_path)
    return FileResponse(static_dir / "index.html")


@app.get("/admin")
def serve_admin():
    """Serves the Administrator analytics & user directory dashboard."""
    admin_path = static_dir / "admin.html"
    if admin_path.exists():
        return FileResponse(admin_path)
    return FileResponse(static_dir / "login.html")
