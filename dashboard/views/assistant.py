import json

import streamlit as st

from dashboard import ui
from medpredict.genai.chatbot import MedicalAssistant
from medpredict.genai.llm import LLMClient

ui.page_header("Medical assistant", "LLM assistant with emergency triage, PubMed grounding, patient context and PHI de-identification.", ":material/forum:")

c1, c2, c3 = st.columns([1, 1, 2])
persona = c1.segmented_control("Audience", ["clinician", "patient"], default="clinician", format_func=str.title)
use_ctx = c2.toggle("Use last risk assessment as context", value="risk_report" in st.session_state)
if c3.button("New conversation", icon=":material/restart_alt:"):
    st.session_state.pop("assistant", None)
    st.session_state.pop("chat", None)

if not LLMClient().available:
    st.info("No `ANTHROPIC_API_KEY` configured — the assistant answers from the PubMed knowledge base (extractive mode). "
            "Emergency triage works in every mode.", icon=":material/cloud_off:")

if "assistant" not in st.session_state or st.session_state.assistant.persona != (persona or "clinician"):
    st.session_state.assistant = MedicalAssistant(persona=persona or "clinician")
    st.session_state.chat = []
bot: MedicalAssistant = st.session_state.assistant

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if not st.session_state.chat:
    st.caption("Try: *Explain how HbA1c and fasting glucose differ for diabetes screening* · "
               "*What lifestyle changes reduce cardiovascular risk most?* · *Summarise the patient's main risk drivers*")

if prompt := st.chat_input("Ask the assistant…"):
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    context = None
    if use_ctx and "risk_report" in st.session_state:
        rep = st.session_state.risk_report
        context = json.dumps({"measurements": st.session_state.risk_patient,
                              "risks": {r.label: f"{r.probability:.0%} ({r.band})" for r in rep.risks},
                              "drivers": {r.label: [f["label"] for f in r.factors[:3]] for r in rep.risks[:3]}}, default=str)
    with st.chat_message("assistant"):
        answer = st.write_stream(bot.stream(prompt, context))
    st.session_state.chat.append({"role": "assistant", "content": answer if isinstance(answer, str) else "".join(answer)})
    if bot.last_sources:
        with st.expander(f"{len(bot.last_sources)} PubMed sources used"):
            for s in bot.last_sources:
                st.markdown(f"- [{s['title']}]({s['url']}) — PMID {s['pmid']}")
ui.disclaimer()
