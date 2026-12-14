import json, uuid
import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command
from src.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", layout="wide")
st.title("Talent Market Scout")

ss = st.session_state
if "app" not in ss:
    ss.app, ss.config, ss.result = build_graph(), None, None

c1, c2 = st.columns(2)
role = c1.text_input("Role", "Data Analyst")
location = c2.text_input("Location", "Bangalore")

if st.button("Run analysis", type="primary"):
    ss.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    with st.spinner("Fetching and analysing postings..."):
        ss.result = ss.app.invoke({"role": role, "location": location}, ss.config)

res = ss.result
if res and "__interrupt__" in res:
    qs = res["__interrupt__"][0].value["questions"]
    st.warning("The agent needs more information")
    for q in qs:
        st.write("- " + q)
    with st.form("clarify"):
        answer = st.text_input("Your answer")
        if st.form_submit_button("Submit") and answer:
            with st.spinner("Continuing..."):
                ss.result = ss.app.invoke(Command(resume=answer), ss.config)
            st.rerun()

elif res and res.get("brief"):
    b = res["brief"]
    st.subheader(f"{b['role']} in {b['location']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Postings", b["posting_count"])
    m2.metric("Hiring outlook", b["hiring_outlook"])
    m3.metric("Median age (days)", b["median_age_days"])
    m4.metric("Posted last 7 days", b["posted_last_7_days"])
    st.write(b["summary"])
    st.caption(f"Outlook reason: {b['outlook_reason']}")
    st.caption(f"Posting momentum ({b['posting_momentum']}): {b['momentum_basis']}")

    st.markdown("#### Insights")
    for i in b["insights"]:
        st.write(f"- {i['finding']} (confidence: {i['confidence']}, {i['postings']} postings)")

    st.markdown("#### Recommendations")
    st.write(f"- Suggested job title: {b['recommended_title']}")
    st.write(f"- Salary band: {b['salary_band']}")
    st.write("- Lead the job description with: " + (", ".join(b["lead_skills"]) or "n/a"))

    left, right = st.columns(2)
    with left:
        st.markdown(f"#### Top skills (confidence: {b['confidence']['skills']})")
        if b["top_skills"]:
            df = pd.DataFrame(b["top_skills"])
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X("postings:Q", title="Postings"),
                y=alt.Y("skill:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=300)),
                tooltip=["skill", "postings", alt.Tooltip("share:Q", format=".0%")],
            )
            st.altair_chart(chart, use_container_width=True)
    with right:
        st.markdown("#### Top employers")
        if b["top_employers"]:
            st.table(pd.DataFrame(b["top_employers"], columns=["Employer", "Postings"]))
        c = b["compensation"]
        st.markdown(f"#### Compensation (confidence: {b['confidence']['compensation']})")
        if c.get("median"):
            st.write(f"Median {c['median']:,} {c['currency']}/year "
                     f"from {c['postings_with_pay']} postings with pay.")
        else:
            st.write("Not enough pay data to report a range.")

    st.markdown("#### Caveats")
    for x in b["caveats"]:
        st.write("- " + x)
    with st.expander("Run notes"):
        for n in b["run_notes"]:
            st.write("- " + n)

    jp, mp = b["files"]
    d1, d2 = st.columns(2)
    d1.download_button("Download JSON", open(jp).read(), file_name=jp.split("/")[-1])
    d2.download_button("Download Markdown", open(mp).read(), file_name=mp.split("/")[-1])