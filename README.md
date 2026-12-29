# DSCE RAG Chatbot & Campus Assistant

An intelligent, context-aware Retrieval-Augmented Generation (RAG) assistant for **Dayananda Sagar College of Engineering (DSCE)**, Bengaluru — complete with a responsive campus web portal, an embeddable floating chat widget, and a full-screen AI workbench.

> **Live Deployment:** [https://dsce-rag-chatbot.onrender.com](https://dsce-rag-chatbot.onrender.com)

---

## Key Features

- **Grounded RAG Pipeline:** Indexes **43 verified DSCE documents** (official 2026–27 circulars, fee structures, academic calendars, AICTE disclosures, department directories, campus facilities, and 40 peer student FAQs) into **182 contextual chunks** in ChromaDB.
- **Multi-Turn Conversational Memory:** Resolves follow-up questions and contextual references across turns.
- **Dynamic Follow-Up Suggestions:** Generates topic-matched next questions based on your previous query, retrieved sources, and answer.
- **Strict Domain Guardrails + Selective Career Mode:** Keeps answers focused strictly on DSCE topics with verified campus contact fallbacks, while selectively allowing **latest IT, software, core engineering, and internship job vacancies** via live job feeds, curated Bengaluru/India job portals, and DSCE Placement Cell / CIL context.
- **Sub-Second Streaming & Small Open-Source LLMs:** Streams ChatGPT-style live token responses via `/api/chat/stream` using fast open-source models on Groq LPUs (`llama-3.1-8b-instant` primary, `openai/gpt-oss-20b`, `llama-3.3-70b-versatile`, `qwen/qwen3-32b`), with background embedding warm-up and an in-memory answer cache.
- **Smooth Sign Up / Login & Admin Console:** Includes a mobile-friendly `/login` page (instant Sign Up, Sign In, and 1-Click Guest access) backed by SQLite + PBKDF2-SHA256, plus a protected `/admin` dashboard where administrators can view user sign-ups, login counts, query logs, and export CSV reports.
- **Responsive Desktop & Mobile UI:**
  - Official-style DSCE web portal (`/`) with collapsible mobile navigation and embedded floating chat widget (`static/widget.js`).
  - Full-screen interactive chat workbench (`/chat`) with tested sample prompts, collapsible source citations, and mobile slide-out drawer.

---

## Architecture Overview

```
[User Query (Web Portal / Floating Widget / Full-Screen /chat)]
                          │
                          ▼
             [FastAPI Backend (main.py)]
                 │                │
                 ▼                ▼
      [ChromaDB Vector Store]   [Multi-Turn Memory]
      (all-MiniLM-L6-v2)
                 │
                 ▼
  [LLM (Groq -> Gemini -> Ollama -> Extractive Fallback)]
                 │
                 ▼
[Markdown Answer + Verified Citations + Topic Suggestions]
```

## Tech Stack

- **Backend:** FastAPI (`uvicorn`), Pydantic
- **Vector Store & Embeddings:** ChromaDB + `sentence-transformers/all-MiniLM-L6-v2`
- **LLM Providers:** Groq API (Primary), Google Gemini API (Secondary), Ollama (Optional local fallback)
- **Frontend:** Responsive HTML/CSS/JavaScript (`static/index.html`, `static/chat.html`, `static/widget.js`) with Marked.js
- **Deployment:** Render (`render.yaml`) & Docker (`Dockerfile`)

---

## Quick Start (Run Locally)

### 1. Clone & Set Up Environment
**Windows (PowerShell):**
```powershell
git clone https://github.com/Sharada157/dsce_knowledge_base.git
cd dsce_knowledge_base
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/Sharada157/dsce_knowledge_base.git
cd dsce_knowledge_base
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy the example environment file and add your Groq or Gemini API key:
```powershell
cp .env.example .env
# Edit .env and set GROQ_API_KEY and/or GEMINI_API_KEY
```

### 3. Build the Vector Index
```powershell
python ingest.py
```

### 4. Start the Web App
With the virtual environment activated:
```powershell
uvicorn main:app --reload --port 8000
```

Or run directly from the project root without activating `.venv` (Windows PowerShell):
```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Once running, open in your browser:
- **Campus Web Portal & Widget:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Sign In / Sign Up:** [http://127.0.0.1:8000/login](http://127.0.0.1:8000/login)
- **Admin Dashboard:** [http://127.0.0.1:8000/admin](http://127.0.0.1:8000/admin) *(requires `ADMIN_EMAIL` & `ADMIN_PASSWORD` in `.env`)*
- **Full-Screen AI Chat:** [http://127.0.0.1:8000/chat](http://127.0.0.1:8000/chat)
- **Interactive API Docs (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Deployment

### Option A: Render (Blueprint — Free Tier Ready)
1. Push your repository to GitHub.
2. Go to [Render Dashboard](https://dashboard.render.com/) &rarr; **New +** &rarr; **Blueprint**.
3. Select the repository `dsce_knowledge_base` (`main` branch). Render automatically detects `render.yaml` and configures CPU-only PyTorch and single-threaded memory limits for the 512 MB free tier.
4. Set `GROQ_API_KEY` and/or `GEMINI_API_KEY` when prompted, then click **Apply**.

### Option B: Docker
```bash
docker build -t dsce-rag-chatbot .
docker run -p 8000:8000 -e GROQ_API_KEY="your_key" dsce-rag-chatbot
```

---

## Project Structure

```
dsce_knowledge_base/
├── dsce_knowledge_base/           # Curated Markdown knowledge base (43 docs)
│   ├── 01_admissions/             # Admissions, Ph.D fellowship, M.Tech specialisations & 2026–27 fees
│   ├── 02_academics/              # UG calendar, exam section, syllabi & scheme index
│   ├── 03_campus_placements/      # Campus contacts, hostels, IEDC, sports, library, scholarships, placements
│   ├── 04_accreditation/          # NAAC, NBA, IQAC, NIRF reports & approvals
│   ├── 05_departments/            # AIML, CSE, ECE, ISE & MCA overviews, faculty directories & labs
│   ├── 06_institution/            # DSCE profile, history/MGVP trust, Principal, AICTE disclosure & offices
│   ├── 07_student_faq/            # 40 student-contributed FAQs (hostels, clubs, commute, exams)
│   ├── _manifest.csv              # Source URLs, types, and metadata index
│   └── README.md                  # Knowledge base coverage & data notes
├── static/                        # Frontend web portal & chat UI
│   ├── index.html                 # Responsive DSCE campus portal
│   ├── chat.html                  # Full-screen & embedded AI chat interface
│   ├── login.html                 # Smooth Sign In, Sign Up & 1-Click Guest page
│   ├── admin.html                 # Protected Administrator analytics & CSV export console
│   └── widget.js                  # Embeddable floating chat widget
├── .env.example                   # Environment variable template
├── .gitignore                     # Git ignore rules
├── auth_service.py                # SQLite auth, PBKDF2 hashing, HMAC sessions & admin analytics
├── Dockerfile                     # Container build definition
├── ingest.py                      # Markdown chunking & ChromaDB ingestion pipeline
├── jobs_service.py                # Hybrid live IT & engineering job vacancy fetcher + portal links
├── main.py                        # FastAPI server, RAG pipeline & API endpoints
├── README.md                      # Project documentation
├── render.yaml                    # Render Blueprint deployment configuration
└── requirements.txt               # Python dependencies
```

---

## Disclaimer
*This is an unofficial student-built project. Information is compiled from public DSCE documents and peer student experiences. Always verify critical admission, fee, and examination details with the official DSCE offices.*
