import sys, uuid, json, shutil, os
from langgraph.types import Command
from src.graph import build_graph

args = [a for a in sys.argv[1:] if not a.startswith("--")]
save_sample = "--sample" in sys.argv
role = args[0] if len(args) > 0 else "Engineer"
location = args[1] if len(args) > 1 else "Texas"

app = build_graph()
config = {"configurable": {"thread_id": str(uuid.uuid4())}}

result = app.invoke({"role": role, "location": location}, config)
while "__interrupt__" in result:
    qs = result["__interrupt__"][0].value["questions"]
    print("\nThe agent needs more info:")
    for i, q in enumerate(qs, 1):
        print(f"  {i}. {q}")
    answer = input("Your answer: ")
    result = app.invoke(Command(resume=answer), config)

print("\nFinal role/location:", result["role"], "|", result["location"])
print("Postings kept:", len(result.get("postings", [])))
print("Broaden retries used:", result.get("fetch_retries"))
for n in result.get("notes", []):
    print(" -", n)

analysis = result.get("analysis")
print("\nANALYSIS:")
print(json.dumps(analysis, indent=2, ensure_ascii=False, default=str))

if analysis:
    comp = analysis["compensation"]
    print("\nQUICK VIEW")
    print(f"Median age of postings: {analysis['demand']['median_age_days']} days")
    print(f"Posted in last 7 days: {analysis['demand']['posted_last_7_days']}")
    print(f"Pay disclosed: {comp['postings_with_pay']} postings "
          f"({comp['disclosure_share']:.0%})")
    if comp["median"] and comp["postings_with_pay"] >= 3:
        print(f"Median pay: {comp['median']:,} {comp['currency']}/year "
              f"(p25 {comp['p25']}, p75 {comp['p75']})")
    else:
        print("Median pay: not enough pay data")
    print("Top skills:")
    for s in analysis["skills"]["top"][:10]:
        print(f"  {s['skill']}: {s['postings']} postings ({s['share']:.0%})")
    print(f"Batches failed: {analysis['batches']['failed']}/{analysis['batches']['total']}")

brief = result.get("brief")
if brief:
    print("\nBRIEF")
    print(brief["summary"])
    print("Hiring outlook:", brief["hiring_outlook"], "|", brief["outlook_reason"])
    print("Posting momentum:", brief["posting_momentum"], "|", brief["momentum_basis"])
    print("Recommended title:", brief["recommended_title"])
    print("Salary band:", brief["salary_band"])
    print("Lead skills:", ", ".join(brief["lead_skills"]))
    print("Confidence:", brief["confidence"])
    print("Run notes:")
    for n in brief["run_notes"]:
        print(" -", n)
    print("Saved:", ", ".join(brief["files"]))

    if save_sample:
        os.makedirs("samples", exist_ok=True)
        for f in brief["files"]:
            shutil.copy(f, os.path.join("samples", os.path.basename(f)))
        print("Copied to samples/")