"""
Dayananda Sagar College of Engineering (DSCE) - AI Campus Assistant
Streamlit Cloud Deployment Application (share.streamlit.io ready)
"""

import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import streamlit as st

# Configure Streamlit Page
st.set_page_config(
    page_title="DSCE Campus Assistant | Dayananda Sagar College of Engineering",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 1. Environment & API Keys Setup (Loads from Streamlit Secrets or .env)
from dotenv import load_dotenv
load_dotenv()

# Environment configuration
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Sync keys from Streamlit Community Cloud secrets if present
try:
    if hasattr(st, "secrets"):
        if "GROQ_API_KEY" in st.secrets:
            os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
        if "GEMINI_API_KEY" in st.secrets:
            os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

# 2. Vector Store Initialization (Auto-ingests on first cloud boot)
CHROMA_DATA_PATH = Path("./chroma_db").resolve()
COLLECTION_NAME = "dsce_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Smart offline configuration: enable offline mode ONLY if local weights are already cached
_hf_cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--sentence-transformers--{EMBEDDING_MODEL}"
if _hf_cache_dir.exists():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

@st.cache_resource(show_spinner=False)
def init_vector_store():
    """Initializes persistent ChromaDB collection, auto-ingesting if necessary."""
    import chromadb
    from chromadb.utils import embedding_functions

    # Auto-ingest if running in a fresh cloud container
    needs_ingestion = not CHROMA_DATA_PATH.exists() or not (CHROMA_DATA_PATH / "chroma.sqlite3").exists()
    if needs_ingestion:
        try:
            with st.spinner("Indexing 112 verified DSCE knowledge base chunks (one-time cloud setup)..."):
                from ingest import ingest_to_chroma
                ingest_to_chroma()
        except Exception as ingest_err:
            st.warning(f"Note on vector indexing: {ingest_err}")

    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DATA_PATH))
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        col = client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
        # If collection is empty, trigger ingestion
        if col.count() == 0:
            from ingest import ingest_to_chroma
            ingest_to_chroma()
            col = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
        return col
    except Exception as e:
        st.error(f"Error loading ChromaDB: {e}")
        return None

collection = init_vector_store()

# Import helper functions and templates from main backend
from main import (
    call_llm,
    contextualize_retrieval_query,
    extract_suggestions_from_answer,
    generate_suggested_questions,
    CAMPUS_KEYWORDS,
    OUT_OF_DOMAIN_PATTERNS,
    OUT_OF_DOMAIN_RESPONSE,
    SYSTEM_PROMPT_TEMPLATE,
    FALLBACK_CONTACTS
)

# 3. Custom CSS Styling (DSCE Navy & Gold theme)
st.markdown("""
<style>
  :root {
    --dsce-navy: #002147;
    --dsce-gold: #c59b27;
  }
  .main-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #002147;
    margin-bottom: 0.15rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
  }
  .sub-title {
    font-size: 0.95rem;
    color: #475569;
    margin-bottom: 1.25rem;
  }
  .badge-tag {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    font-size: 0.76rem;
    padding: 0.2rem 0.55rem;
    border-radius: 9999px;
    font-weight: 600;
  }
  .sources-box {
    margin-top: 0.65rem;
    padding: 0.5rem 0.75rem;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    font-size: 0.82rem;
  }
  .suggestion-btn {
    border-radius: 20px !important;
    font-size: 0.82rem !important;
  }
</style>
""", unsafe_allow_html=True)

# 4. Sidebar Controls
with st.sidebar:
    st.markdown("### 🎓 DSCE Campus Assistant")
    st.markdown("**Dayananda Sagar College of Engineering**  \n*Autonomous Institution Affiliated to VTU*")
    st.markdown("---")
    
    st.markdown("**🏛️ Official Institution Codes:**")
    st.markdown("- **KCET Code:** `E034`\n- **COMED-K Code:** `E040`\n- **PGCET Code:** `T818`")
    
    st.markdown("**📞 Key Campus Contacts:**")
    st.markdown("""
    - **Admissions:** 080-42161750 / 51
    - **Girls Hostel:** 080-42161727
    - **Boys Hostel:** 080-42161701
    - **Fee Counter:** Bldg 1, Rm 206
    - **Controller of Exams:** 080-42161770
    """)
    
    st.markdown("---")
    st.markdown("**⚡ Engine Status:**")
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    if has_groq:
        st.success("🟢 Groq LPU (< 2.0s Fast Inference)")
    else:
        st.info("🟡 Fallback Inference Mode")
        
    st.markdown(f"**📚 Vector Store:** 112 chunks indexed")

    st.markdown("---")
    st.markdown("**📐 Chatbot Size / Layout:**")
    chat_size = st.radio(
        "Display size:",
        ["Standard (Default)", "Compact", "Expanded (Wide)"],
        index=0,
        label_visibility="collapsed"
    )
    if chat_size == "Compact":
        st.markdown("<style>.block-container { max-width: 720px !important; margin: 0 auto !important; }</style>", unsafe_allow_html=True)
    elif chat_size == "Expanded (Wide)":
        st.markdown("<style>.block-container { max-width: 1400px !important; }</style>", unsafe_allow_html=True)
    else:
        st.markdown("<style>.block-container { max-width: 980px !important; margin: 0 auto !important; }</style>", unsafe_allow_html=True)
    
    if st.button("🔄 Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = "dsce_" + str(int(time.time()))
        st.rerun()

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = "dsce_" + str(int(time.time()))
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# Top Banner
st.markdown("""
<div class="main-title">
  <span>🏛️</span> Dayananda Sagar College of Engineering (DSCE)
</div>
<div class="sub-title">
  Official 2026–27 Knowledge Assistant · Autonomous Institution Affiliated to VTU · NAAC 'A+' Grade
</div>
""", unsafe_allow_html=True)

# 5. Three Main Tabs
tab_chat, tab_portal, tab_docs = st.tabs([
    "💬 AI Campus Assistant",
    "🏛️ Realistic DSCE Website",
    "📚 Verified Knowledge Base"
])

# ----------------- TAB 1: INTERACTIVE CHATBOT -----------------
with tab_chat:
    # Quick Topic Starter Buttons
    st.markdown("**Quick Topics:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("💰 1st Year COMED-K Fee 2026-27", use_container_width=True):
            st.session_state.pending_query = "What is the 1st year B.E. COMED-K fee structure for 2026-27?"
        if st.button("🏛️ Difference: DSCE vs DSU vs DSATM", use_container_width=True):
            st.session_state.pending_query = "What is the difference between DSCE, DSU, and DSATM?"
    with col2:
        if st.button("🏢 Management Quota Fees (CSE/AIML)", use_container_width=True):
            st.session_state.pending_query = "What is the management quota tuition fee for CSE and AIML?"
        if st.button("🏠 Hostel Curfews & Mess Rules", use_container_width=True):
            st.session_state.pending_query = "What are the hostel options, curfews, and mess meal hours?"
    with col3:
        if st.button("💼 CSE Placement Packages", use_container_width=True):
            st.session_state.pending_query = "What is the average and highest placement package for Computer Science?"
        if st.button("🚇 Metro & BMTC Route 15-E", use_container_width=True):
            st.session_state.pending_query = "What is the official campus address of DSCE, nearest metro station, and bus stops?"

    st.markdown("---")

    # Display Chat History
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🎓"):
            st.markdown("""
            **Hello! I am your DSCE Campus Assistant.**  
            I can help you with verified 2026–27 information regarding:
            - **Admissions & Fees:** KEA/CET, COMED-K, Management Quota fees.
            - **Academics:** Odd-sem calendar, autonomous exams, 85% attendance rule.
            - **Hostel & Campus:** Boys & Girls hostels, curfews, mess food, campus address.
            - **Placements & Clubs:** Point Blank coding society, CSE placement packages, and the *FURORE* fest.

            Type your question below or click a quick topic above!
            """)

    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "🎓"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            
            # Show collapsible sources if present
            if msg.get("sources"):
                with st.expander(f"📑 Citations & Verified Sources ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        url_label = f"[{s['title']}]({s['source_url']})" if s['source_url'].startswith("http") else s['title']
                        st.markdown(f"- 📄 **{url_label}** &bull; *Section: {s.get('section', 'General')}*")

    # RAG Response Processing Function
    def process_rag_query(user_query: str):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_query})
        
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        with st.chat_message("assistant", avatar="🎓"):
            message_placeholder = st.empty()
            
            # 1. Regex Guardrail for obvious out-of-domain queries
            q_lower = user_query.lower()
            if any(re.search(pat, q_lower) for pat in OUT_OF_DOMAIN_PATTERNS):
                answer = OUT_OF_DOMAIN_RESPONSE
                sources = []
                suggestions = [
                    "What is the 1st year B.E. COMEDK fee for 2026-27?",
                    "What is the difference between DSCE, DSU, and DSATM?",
                    "What are the hostel curfew timings and mess rules?"
                ]
                message_placeholder.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "suggestions": suggestions
                })
                return

            # 2. Contextualize query with prior history
            history_tuples = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
            retrieval_query = contextualize_retrieval_query(user_query, history_tuples)

            # 3. Retrieve chunks from ChromaDB (with safe auto-reconnect)
            global collection
            if collection is None:
                collection = init_vector_store()

            if collection is None:
                error_msg = "⚠️ The DSCE knowledge base vector store is currently indexing. Please wait a moment and send your question again."
                message_placeholder.markdown(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "sources": [],
                    "suggestions": []
                })
                return

            try:
                results = collection.query(
                    query_texts=[retrieval_query],
                    n_results=4
                )
            except Exception as q_err:
                # If query fails, re-initialize once
                collection = init_vector_store()
                if collection is not None:
                    results = collection.query(query_texts=[retrieval_query], n_results=4)
                else:
                    raise q_err

            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0] if "distances" in results else []
            min_dist = min(distances) if distances else 1.0

            # 4. Vector distance threshold for out-of-domain queries
            has_campus_term = any(k in q_lower for k in CAMPUS_KEYWORDS)
            if min_dist >= 0.76 and not has_campus_term:
                answer = OUT_OF_DOMAIN_RESPONSE
                sources = []
                suggestions = [
                    "What is the 1st year B.E. COMEDK fee for 2026-27?",
                    "What is the difference between DSCE, DSU, and DSATM?",
                    "What are the hostel curfew timings and mess rules?"
                ]
                message_placeholder.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "suggestions": suggestions
                })
                return

            # Format context and sources
            context_parts = []
            sources = []
            seen_urls = set()
            for doc, meta in zip(documents, metadatas):
                context_parts.append(doc)
                url = meta.get("source_url", "")
                title = meta.get("title", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({
                        "title": title,
                        "source_url": url,
                        "section": meta.get("section", "")
                    })

            context_str = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant documents found."
            history_str = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-6:-1]])

            # Build Prompt
            full_prompt = SYSTEM_PROMPT_TEMPLATE.format(
                context=context_str,
                history=history_str if history_str else "None",
                query=user_query
            )

            # Generate Answer via Groq/Gemini
            with st.spinner("Analyzing verified DSCE records..."):
                raw_answer = call_llm(full_prompt)
                answer, llm_suggestions = extract_suggestions_from_answer(raw_answer)

            if not answer:
                if documents:
                    answer = f"Based on verified Dayananda Sagar College of Engineering (DSCE) records:\n\n{documents[0]}"
                else:
                    answer = FALLBACK_CONTACTS

            # Clean sources if refusal was returned
            ans_lower = answer.lower()
            if "outside of dsce" in ans_lower or "cannot assist with general" in ans_lower or ("dsce campus assistant" in ans_lower and "cannot assist" in ans_lower):
                sources = []

            # Display response
            message_placeholder.markdown(answer)

            # Show collapsible sources accordion
            if sources:
                with st.expander(f"📑 Citations & Verified Sources ({len(sources)})"):
                    for s in sources:
                        url_label = f"[{s['title']}]({s['source_url']})" if s['source_url'].startswith("http") else s['title']
                        st.markdown(f"- 📄 **{url_label}** &bull; *Section: {s.get('section', 'General')}*")

            # Suggestions (use LLM contextual follow-ups or topic-aware fallback)
            suggestions = (
                llm_suggestions
                if llm_suggestions and not ("outside of dsce" in ans_lower or "cannot assist" in ans_lower)
                else generate_suggested_questions(user_query, answer, sources)
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "suggestions": suggestions
            })

    # Handle Pending Query from quick buttons
    if st.session_state.pending_query:
        pq = st.session_state.pending_query
        st.session_state.pending_query = None
        process_rag_query(pq)
        st.rerun()

    # Chat Input Box
    user_input = st.chat_input("Ask about DSCE admissions, fees, hostel rules, placements, transit...")
    if user_input:
        process_rag_query(user_input.strip())
        st.rerun()

# ----------------- TAB 2: REALISTIC DSCE WEBSITE PORTAL -----------------
with tab_portal:
    st.markdown("""
    ### 🏛️ Authentic DSCE College Website & Embedded Widget
    
    > **Note on Architecture:**
    > - **FastAPI Web Service (`main.py`):** Runs the full web experience where the realistic DSCE website serves the floating popup widget with drag-to-resize, S/M/L buttons, maximize, and minimize. You can deploy `main.py` for free on **Render.com** using the `render.yaml` in this repository to get the live shareable URL!
    > - **Streamlit (`app.py`):** Provides the fast, serverless chat assistant above on **Streamlit Community Cloud**.
    """)
    index_file = Path("./static/index.html")
    if index_file.exists():
        html_code = index_file.read_text(encoding="utf-8")
        st.components.v1.html(html_code, height=880, scrolling=True)
    else:
        st.error("static/index.html not found.")

# ----------------- TAB 3: VERIFIED KNOWLEDGE BASE BROWSER -----------------
with tab_docs:
    st.markdown("### 📚 Official Knowledge Base & Circulars")
    st.markdown("Browse the 17 verified official Dayananda Sagar College of Engineering documents indexed in the vector store:")
    
    docs_dir = Path("./dsce_knowledge_base")
    if docs_dir.exists():
        md_files = list(docs_dir.rglob("*.md"))
        file_map = {f.stem.replace("-", " ").title(): f for f in sorted(md_files)}
        
        selected_doc = st.selectbox("Select document to inspect:", list(file_map.keys()))
        if selected_doc:
            doc_path = file_map[selected_doc]
            doc_content = doc_path.read_text(encoding="utf-8")
            st.markdown(f"**File Location:** `{doc_path}`")
            with st.container(border=True):
                st.markdown(doc_content)
    else:
        st.error("Knowledge base directory not found.")
