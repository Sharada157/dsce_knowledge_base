"""
Hybrid Job Vacancy Service for DSCE Campus & Career Assistant.

Selectively fetches live IT, software, core engineering, and internship openings
for engineering students using:
1. Optional India Jobs APIs (Adzuna India / JSearch RapidAPI when keys are set)
2. Free no-key live public job feeds (Remotive / Arbeitnow) with strict role filtering
3. Pre-filtered India / Bengaluru job-portal deep links (LinkedIn, Naukri, Internshala, Unstop)
"""

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus
import requests

# Simple in-memory TTL cache: {cache_key: (timestamp, payload)}
_JOBS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 600  # 10 minutes

JOB_INTENT_KEYWORDS = {
    "job", "jobs", "vacancy", "vacancies", "opening", "openings", "hiring",
    "recruit", "recruiting", "recruitment", "internship", "internships", "intern",
    "fresher", "freshers", "off-campus", "off campus", "career", "careers", "apply"
}

ALLOWED_JOB_SECTORS = {
    "it", "software", "tech", "developer", "development", "sde", "swe", "engineer",
    "engineering", "programming", "coder", "coding", "python", "java", "javascript",
    "react", "node", "backend", "frontend", "full stack", "fullstack", "devops",
    "cloud", "aws", "azure", "data", "analytics", "analyst", "ai", "ml", "aiml",
    "cyber", "security", "qa", "testing", "automation", "ece", "electronics",
    "vlsi", "embedded", "iot", "mechanical", "mech", "civil", "cad", "biotech",
    "ise", "cse", "eee", "mca", "fresher", "graduate", "internship", "internships",
    "bengaluru", "bangalore", "remote", "india", "sector", "industry", "companies",
    "vacancy", "vacancies", "opening", "openings", "hiring", "job", "jobs"
}

NON_TECH_BLOCK_TERMS = {
    "nurse", "doctor", "medical", "chef", "cook", "driver", "sales executive",
    "real estate", "tutor", "teacher", "acting", "model", "salon", "plumber",
    "electrician", "accountant", "ca ", "hr recruiter", "fashion"
}

# Queries primarily about DSCE's internal placement stats/offices should stay in DSCE RAG
_DSCE_INTERNAL_PLACEMENT_MARKERS = {
    "dsce", "dayananda", "highest package", "average package", "placement stats",
    "placement statistics", "placement cell", "cil", "placed", "percentage placed"
}

_STOP_WORDS = {
    "what", "are", "is", "the", "latest", "current", "new", "recent", "any", "show",
    "me", "give", "find", "list", "top", "best", "good", "for", "in", "at", "of",
    "and", "or", "to", "with", "sector", "sectors", "like", "etc", "roles", "role",
    "positions", "position", "opportunities", "opportunity", "available", "now",
    "today", "can", "you", "tell", "about", "please", "how", "get", "apply"
}


def is_job_vacancy_query(query: str) -> bool:
    """Return True when query asks for external/sector IT or engineering job vacancies."""
    q = query.lower().strip()
    words = set(re.findall(r"[a-z0-9\-]+", q))

    if any(bad in q for bad in NON_TECH_BLOCK_TERMS):
        return False

    has_job_intent = bool(words & JOB_INTENT_KEYWORDS) or any(
        phrase in q for phrase in ("off-campus", "off campus", "job market", "job opening")
    )
    if not has_job_intent:
        return False

    # Purely internal DSCE placement stats questions belong to the DSCE RAG pipeline
    if any(marker in q for marker in _DSCE_INTERNAL_PLACEMENT_MARKERS) and not any(
        ext in q for ext in ("latest", "vacancies", "vacancy", "opening", "openings", "off-campus", "off campus", "sector", "it ", "remote", "bengaluru", "bangalore", "internship")
    ):
        return False

    return bool(words & ALLOWED_JOB_SECTORS)


def extract_job_search_params(query: str) -> Dict[str, str]:
    """Extract clean search terms, location hint, and sector label from user query."""
    q = query.lower()
    tokens = [t for t in re.findall(r"[a-z0-9\+\#]+", q) if t not in _STOP_WORDS]

    location = "Bengaluru"
    if "remote" in q:
        location = "Remote"
    elif "hyderabad" in q:
        location = "Hyderabad"
    elif "pune" in q:
        location = "Pune"
    elif "chennai" in q:
        location = "Chennai"
    elif "delhi" in q or "ncr" in q or "noida" in q or "gurgaon" in q:
        location = "Delhi NCR"
    elif "india" in q and "bengaluru" not in q and "bangalore" not in q:
        location = "India"

    is_internship = any(w in q for w in ("internship", "internships", "intern"))
    is_core = any(w in q for w in ("ece", "vlsi", "embedded", "electronics", "mechanical", "mech", "civil", "cad", "biotech", "eee"))

    # Build concise role query for APIs & portals
    role_tokens = [
        t for t in tokens
        if t not in {"job", "jobs", "vacancy", "vacancies", "opening", "openings", "hiring",
                     "bengaluru", "bangalore", "india", "hyderabad", "pune", "chennai",
                     "remote", "fresher", "freshers", "off", "campus", "career", "careers",
                     "internship", "internships", "intern"}
    ]
    # Normalize "it software engineering" -> "software engineering" for cleaner job-board search hits
    if "it" in role_tokens and any(w in role_tokens for w in ("software", "developer", "engineering", "engineer")):
        role_tokens = [t for t in role_tokens if t != "it"]

    if role_tokens == ["it"]:
        role_query = "software developer"
    elif role_tokens:
        role_query = " ".join(role_tokens[:4])
    elif is_internship:
        role_query = "software engineering"
    elif is_core:
        role_query = "core engineering"
    else:
        role_query = "software engineer"

    sector = "internship" if is_internship else ("core_engineering" if is_core else "it_software")
    return {
        "role_query": role_query,
        "role_display": format_role_display(role_query, is_internship),
        "location": location,
        "sector": sector,
        "is_fresher": str("fresher" in q or "entry" in q or "graduate" in q or is_internship).lower(),
    }


_UPPER_ACRONYMS = {"it", "ece", "cse", "ise", "eee", "ai", "ml", "aiml", "vlsi", "qa", "ui", "ux", "cad", "iot", "sde", "swe"}


def format_role_display(role_query: str, is_internship: bool = False) -> str:
    """Format role string cleanly with proper uppercase engineering acronyms."""
    words = [w.upper() if w.lower() in _UPPER_ACRONYMS else w.title() for w in role_query.split()]
    label = " ".join(words)
    if is_internship and "intern" not in role_query.lower():
        label = f"{label} Internships"
    return label


_NON_ENGLISH_JOB_MARKERS = (
    "(m/w/d)", "(w/m/d)", "(m/w/x)", "(d/m/w)", " für ", " und ", " mit ",
    "werkstudent", "praktikum", "ausbildung", "teilzeit", "vollzeit", "entwickler", "ingenieur"
)


def _matches_role(job_title: str, tags: List[str], role_query: str) -> bool:
    """Filter out non-English or unrelated non-tech jobs returned by broad search endpoints."""
    title_lower = job_title.lower()
    if any(marker in title_lower for marker in _NON_ENGLISH_JOB_MARKERS) or any(c in job_title for c in "äöüßÄÖÜ"):
        return False

    haystack = f"{title_lower} {' '.join(tags).lower()}"
    if any(bad in haystack for bad in NON_TECH_BLOCK_TERMS):
        return False

    tech_markers = {
        "software", "developer", "engineer", "engineering", "data", "analyst", "ai", "ml",
        "machine learning", "cloud", "devops", "sre", "python", "java", "react", "node",
        "frontend", "backend", "full stack", "fullstack", "qa", "test", "cyber", "security",
        "embedded", "vlsi", "firmware", "hardware", "mechanical", "civil", "cad", "intern",
        "it ", "architect", "database", "sql", "android", "ios", "mobile", "web", "network"
    }
    if not any(m in haystack for m in tech_markers):
        return False

    role_words = [w for w in role_query.lower().split() if len(w) >= 2 and w not in {"it", "ece", "cse", "ise", "engineer", "engineering", "developer", "intern"}]
    if role_words:
        return any(w in haystack for w in role_words)
    return True


def _fetch_adzuna_india(role_query: str, location: str, limit: int = 5) -> List[Dict[str, str]]:
    """Fetch live India/Bengaluru openings from Adzuna if credentials are configured."""
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return []

    try:
        params = {
            "app_id": app_id,
            "app_key": app_key,
            "what": role_query,
            "results_per_page": limit,
            "content-type": "application/json",
        }
        if location not in {"Remote", "India"}:
            params["where"] = location
        res = requests.get("https://api.adzuna.com/v1/api/jobs/in/search/1", params=params, timeout=4.0)
        if res.status_code != 200:
            return []
        items = res.json().get("results", [])
        jobs: List[Dict[str, str]] = []
        for item in items[:limit]:
            jobs.append({
                "title": item.get("title", "Engineering Role"),
                "company": (item.get("company") or {}).get("display_name", "Hiring Company"),
                "location": (item.get("location") or {}).get("display_name", location),
                "type": item.get("contract_time") or "Full-time",
                "posted": (item.get("created") or "")[:10],
                "url": item.get("redirect_url", ""),
                "source": "Adzuna India",
            })
        return jobs
    except Exception as e:
        print(f"[Jobs Notice: Adzuna error: {e}]")
        return []


def _fetch_jsearch(role_query: str, location: str, limit: int = 5) -> List[Dict[str, str]]:
    """Fetch live India/Bengaluru openings from JSearch (RapidAPI) if key is configured."""
    api_key = os.getenv("JSEARCH_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        q_str = f"{role_query} in {location} India" if location != "India" else f"{role_query} in India"
        res = requests.get(
            "https://jsearch.p.rapidapi.com/search",
            headers={"X-RapidAPI-Key": api_key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"},
            params={"query": q_str, "page": "1", "num_pages": "1", "date_posted": "week"},
            timeout=4.0,
        )
        if res.status_code != 200:
            return []
        items = res.json().get("data", [])
        jobs: List[Dict[str, str]] = []
        for item in items[:limit]:
            city = item.get("job_city") or ""
            country = item.get("job_country") or "IN"
            loc_str = f"{city}, {country}".strip(", ") if city else location
            jobs.append({
                "title": item.get("job_title", "Engineering Role"),
                "company": item.get("employer_name", "Hiring Company"),
                "location": loc_str,
                "type": item.get("job_employment_type", "Full-time"),
                "posted": (item.get("job_posted_at_datetime_utc") or "")[:10],
                "url": item.get("job_apply_link") or item.get("job_google_link", ""),
                "source": "JSearch (India)",
            })
        return jobs
    except Exception as e:
        print(f"[Jobs Notice: JSearch error: {e}]")
        return []


def _fetch_remotive(role_query: str, limit: int = 5) -> List[Dict[str, str]]:
    """Fetch free no-key live tech openings from Remotive filtered to engineering/IT roles."""
    try:
        category = "data" if any(k in role_query for k in ("data", "analyst", "ml", "ai")) else "software-dev"
        res = requests.get(
            "https://remotive.com/api/remote-jobs",
            params={"category": category, "search": role_query, "limit": 20},
            timeout=3.5,
        )
        if res.status_code != 200:
            return []
        items = res.json().get("jobs", [])
        # Retry broader category without narrow search string if zero hits
        if not items:
            res = requests.get("https://remotive.com/api/remote-jobs", params={"category": category, "limit": 15}, timeout=3.5)
            items = res.json().get("jobs", []) if res.status_code == 200 else []

        jobs: List[Dict[str, str]] = []
        for item in items:
            title = item.get("title", "")
            tags = item.get("tags") or []
            if not _matches_role(title, tags, role_query):
                continue
            jobs.append({
                "title": title,
                "company": item.get("company_name", "Tech Company"),
                "location": item.get("candidate_required_location") or "Remote / Global",
                "type": (item.get("job_type") or "full_time").replace("_", " ").title(),
                "posted": (item.get("publication_date") or "")[:10],
                "url": item.get("url", ""),
                "source": "Remotive (Live Remote Feed)",
            })
            if len(jobs) >= limit:
                break
        return jobs
    except Exception as e:
        print(f"[Jobs Notice: Remotive error: {e}]")
        return []


def _fetch_arbeitnow(role_query: str, limit: int = 5) -> List[Dict[str, str]]:
    """Fetch supplemental live engineering postings from Arbeitnow public board."""
    try:
        res = requests.get("https://www.arbeitnow.com/api/job-board-api", timeout=3.5)
        if res.status_code != 200:
            return []
        items = res.json().get("data", [])
        jobs: List[Dict[str, str]] = []
        for item in items:
            title = item.get("title", "")
            tags = item.get("tags") or []
            if not _matches_role(title, tags, role_query):
                continue
            loc = "Remote" if item.get("remote") else (item.get("location") or "Global")
            jtypes = item.get("job_types") or []
            jobs.append({
                "title": title,
                "company": item.get("company_name", "Hiring Company"),
                "location": loc,
                "type": jtypes[0] if jtypes else "Full-time",
                "posted": "",
                "url": item.get("url", ""),
                "source": "Arbeitnow (Live Tech Feed)",
            })
            if len(jobs) >= limit:
                break
        return jobs
    except Exception as e:
        print(f"[Jobs Notice: Arbeitnow error: {e}]")
        return []


def build_portal_links(role_query: str, location: str, sector: str) -> List[Dict[str, str]]:
    """Build curated India / Bengaluru job-board search links tailored to the query."""
    kw_encoded = quote_plus(role_query)
    loc_for_search = "Bengaluru, Karnataka, India" if location in {"Bengaluru", "Remote"} else f"{location}, India"
    loc_encoded = quote_plus(loc_for_search)
    slug = re.sub(r"[^a-z0-9]+", "-", role_query.lower()).strip("-") or "software-engineer"
    naukri_loc = "bengaluru" if location in {"Bengaluru", "Remote", "India"} else location.lower().replace(" ", "-")

    role_display = format_role_display(role_query, sector == "internship")
    links = [
        {
            "portal": "LinkedIn Jobs",
            "label": f"{role_display} in {loc_for_search}",
            "url": f"https://www.linkedin.com/jobs/search/?keywords={kw_encoded}&location={loc_encoded}&f_TPR=r604800",
        },
        {
            "portal": "Naukri.com",
            "label": f"{role_display} Openings ({naukri_loc.title()})",
            "url": f"https://www.naukri.com/{slug}-jobs-in-{naukri_loc}",
        },
        {
            "portal": "Unstop",
            "label": f"Fresher & Off-Campus Drives ({role_display})",
            "url": f"https://unstop.com/jobs?searchTerm={kw_encoded}",
        },
    ]

    if sector == "internship":
        links.append({
            "portal": "Internshala",
            "label": f"{role_display} in {naukri_loc.title()}",
            "url": f"https://internshala.com/internships/keywords-{quote_plus(role_query)}/",
        })
    else:
        links.append({
            "portal": "Internshala (Fresher Jobs)",
            "label": f"Entry-Level {role_display} Jobs",
            "url": f"https://internshala.com/jobs/keywords-{quote_plus(role_query)}/",
        })
    return links


def fetch_hybrid_job_vacancies(query: str) -> Dict[str, Any]:
    """Fetch hybrid live job vacancies + curated India portal links with 10-min caching."""
    params = extract_job_search_params(query)
    cache_key = f"{params['role_query']}|{params['location']}|{params['sector']}"
    now = time.time()

    cached = _JOBS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
        return cached[1]

    role_query = params["role_query"]
    location = params["location"]
    sector = params["sector"]

    # 1. Try optional India APIs first (Adzuna India / JSearch)
    live_jobs = _fetch_adzuna_india(role_query, location, limit=5)
    if len(live_jobs) < 3:
        live_jobs.extend(_fetch_jsearch(role_query, location, limit=5 - len(live_jobs)))

    # 2. Supplement with free no-key live public APIs (Remotive + Arbeitnow)
    if len(live_jobs) < 5:
        live_jobs.extend(_fetch_remotive(role_query, limit=5 - len(live_jobs)))
    if len(live_jobs) < 4:
        live_jobs.extend(_fetch_arbeitnow(role_query, limit=5 - len(live_jobs)))

    # Deduplicate by (title, company)
    seen = set()
    unique_jobs: List[Dict[str, str]] = []
    for job in live_jobs:
        key = (job["title"].lower(), job["company"].lower())
        if key not in seen:
            seen.add(key)
            unique_jobs.append(job)

    portal_links = build_portal_links(role_query, location, sector)

    payload = {
        "params": params,
        "live_jobs": unique_jobs[:6],
        "portal_links": portal_links,
        "has_india_api": bool(
            (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY"))
            or os.getenv("JSEARCH_API_KEY")
        ),
    }
    _JOBS_CACHE[cache_key] = (now, payload)
    return payload


def format_jobs_context(payload: Dict[str, Any]) -> str:
    """Format live jobs & curated portal links as grounded context for the LLM."""
    params = payload["params"]
    live_jobs = payload["live_jobs"]
    portal_links = payload["portal_links"]

    lines = [
        f"SEARCH PARAMETERS: Role='{params['role_query']}', Preferred Location='{params['location']}', Sector='{params['sector']}'",
        "",
        "LIVE JOB OPENINGS FETCHED RIGHT NOW:",
    ]
    if live_jobs:
        for idx, j in enumerate(live_jobs, 1):
            posted_part = f" | Posted: {j['posted']}" if j.get("posted") else ""
            lines.append(
                f"{idx}. **{j['title']}** at **{j['company']}** — Location: {j['location']} | Type: {j['type']}{posted_part} | Source: {j['source']} | Apply URL: {j['url']}"
            )
    else:
        lines.append("No live API openings matched this exact core/niche filter right now; direct India job-board search links below provide live openings.")

    lines.append("")
    lines.append("CURATED INDIA / BENGALURU JOB PORTAL SEARCH LINKS:")
    for p in portal_links:
        lines.append(f"- **{p['portal']}** ({p['label']}): {p['url']}")

    return "\n".join(lines)
