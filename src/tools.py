import os, json, time, hashlib
from pathlib import Path
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)
BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


def _normalise(job: dict) -> dict:
    """Keep only the fields we need. Predicted salaries are NOT real disclosures."""
    predicted = str(job.get("salary_is_predicted", "0")) == "1"
    return {
        "id": str(job.get("id")),
        "title": job.get("title", ""),
        "company": (job.get("company") or {}).get("display_name", "Unknown"),
        "location": (job.get("location") or {}).get("display_name", ""),
        "created": job.get("created", ""),
        "salary_min": None if predicted else job.get("salary_min"),
        "salary_max": None if predicted else job.get("salary_max"),
        "description": (job.get("description") or "")[:600],
        "url": job.get("redirect_url", ""),
    }


@tool
def search_jobs(what: str, where: str, country: str = "in",
                page: int = 1, max_days_old: int = 30) -> dict:
    """Search real job postings from the Adzuna API.

    Args:
        what: job title or keywords, e.g. 'data analyst'
        where: city, state or region, e.g. 'Bangalore'
        country: Adzuna country code, e.g. in, us, gb, au, ca, sg
        page: result page number starting at 1 (50 postings per page)
        max_days_old: only postings newer than this many days
    Returns a dict with total_count, postings (list) and error (None or text).
    """
    params = {
        "app_id": os.getenv("ADZUNA_APP_ID"),
        "app_key": os.getenv("ADZUNA_APP_KEY"),
        "what": what, "where": where,
        "results_per_page": 50,
        "max_days_old": max_days_old,
        "sort_by": "date",
        "content-type": "application/json",
    }
    key_src = json.dumps([country, page, what, where, max_days_old], sort_keys=True)
    cache_file = CACHE_DIR / (hashlib.md5(key_src.encode()).hexdigest() + ".json")
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = BASE.format(country=country.lower(), page=page)
    last_error = None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 200:
                data = r.json()
                out = {
                    "total_count": data.get("count", 0),
                    "postings": [_normalise(j) for j in data.get("results", [])],
                    "error": None,
                }
                cache_file.write_text(json.dumps(out), encoding="utf-8")
                return out
            if r.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {r.status_code}"
                time.sleep(2 ** attempt)
                continue
            return {"total_count": 0, "postings": [], "error": f"HTTP {r.status_code}"}
        except requests.RequestException as e:
            last_error = str(e)
            time.sleep(2 ** attempt)
    return {"total_count": 0, "postings": [], "error": last_error}