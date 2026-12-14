import os, json
import requests
from dotenv import load_dotenv

load_dotenv()

url = "https://api.adzuna.com/v1/api/jobs/in/search/1"
params = {
    "app_id": os.getenv("ADZUNA_APP_ID"),
    "app_key": os.getenv("ADZUNA_APP_KEY"),
    "what": "data analyst",
    "where": "Bangalore",
    "results_per_page": 50,
    "content-type": "application/json",
}

r = requests.get(url, params=params, timeout=20)
print("Status:", r.status_code)
data = r.json()
with open("adzuna_sample.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
print("Total count:", data.get("count"))
for job in data.get("results", [])[:5]:
    print(job["title"], "|", job["company"]["display_name"],
          "|", job.get("salary_min"), job.get("salary_max"))