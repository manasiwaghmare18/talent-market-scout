import sys, uuid
from langgraph.types import Command
from src.graph import build_graph

role = sys.argv[1] if len(sys.argv) > 1 else "Engineer"
location = sys.argv[2] if len(sys.argv) > 2 else "Texas"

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