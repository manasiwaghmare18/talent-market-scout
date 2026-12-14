from src.tools import search_jobs

res = search_jobs.invoke({"what": "data analyst", "where": "Bangalore", "country": "in"})
print("error:", res["error"])
print("total:", res["total_count"], "| returned:", len(res["postings"]))
print(res["postings"][0])