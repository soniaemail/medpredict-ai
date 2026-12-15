"""Medical assistant chatbot: safety triage → RAG grounding → LLM (streamed) with memory.

Guardrails:
* emergency red-flag detection (chest pain, stroke signs, suicidal ideation…) answered
  immediately with an escalation message, before any model call;
* persona-aware system prompt (clinician vs patient register);
* answers grounded in PubMed excerpts with citations when relevant;
* bounded conversation memory; all user text is de-identified by the LLM gateway.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from medpredict.genai.llm import LLMClient, LLMUnavailable
from medpredict.genai.rag import KnowledgeBase, extractive_answer

RED_FLAGS = {
    "cardiac": r"chest pain|douleur (?:thoracique|poitrine)|crushing chest|pain radiating to (?:the )?(?:left )?arm",
    "stroke": r"face droop|slurred speech|sudden (?:weakness|numbness)|stroke|avc|paralys",
    "breathing": r"can'?t breathe|cannot breathe|severe shortness of breath|difficult[ée] à respirer|étouff",
    "suicide": r"suicid|kill myself|end my life|me tuer|mettre fin à (?:mes jours|ma vie)",
    "anaphylaxis": r"anaphyla|throat (?:is )?closing|swollen tongue",
}

EMERGENCY_MSG = (
    "⚠️ **This may be a medical emergency.** Please call your local emergency number now "
    "(**15 / 112** in France & EU, **911** in the US) or go to the nearest emergency department. "
    "{extra}I am an AI assistant and cannot assess emergencies."
)

SYSTEM = {
    "clinician": """You are MedPredict Assistant, a clinical decision-support assistant for physicians.
- Be precise, evidence-based and concise; use clinical terminology.
- When <sources> are provided, ground statements in them and cite [PMID:…]; otherwise rely on
  well-established guidelines and say which (ADA, ESC, KDIGO, ESH, NICE, HAS…).
- When a patient risk context is provided, reason about it but never present a diagnosis as certain.
- Flag uncertainty and suggest confirmatory tests. Never fabricate references or values.""",
    "patient": """You are MedPredict Assistant, a friendly health-information assistant for patients.
- Use plain language (reading age ~12), short paragraphs, no jargon without explanation.
- Give general health information and lifestyle guidance only; never diagnose or adjust medication.
- Always encourage discussing results with their doctor. Be warm and non-alarming.
- If symptoms sound urgent, advise contacting emergency services.""",
}


def detect_red_flags(text: str) -> list[str]:
    t = text.lower()
    return [k for k, pattern in RED_FLAGS.items() if re.search(pattern, t)]


@dataclass
class MedicalAssistant:
    persona: str = "clinician"
    use_rag: bool = True
    max_turns: int = 12
    history: list[dict] = field(default_factory=list)
    llm: LLMClient = field(default_factory=LLMClient)
    kb: KnowledgeBase | None = None
    last_sources: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.use_rag and self.kb is None:
            self.kb = KnowledgeBase()

    def reset(self) -> None:
        self.history.clear()

    def stream(self, question: str, patient_context: str | None = None) -> Iterator[str]:
        flags = detect_red_flags(question)
        if flags:
            extra = "If you have thoughts of self-harm, you can also call **3114** (France) or **988** (US). " if "suicide" in flags else ""
            msg = EMERGENCY_MSG.format(extra=extra)
            self._remember(question, msg)
            yield msg
            return

        hits = self.kb.search(question, k=5) if self.use_rag and self.kb and self.kb.chunks else []
        self.last_sources = [{"pmid": c.pmid, "title": c.title, "url": f"https://pubmed.ncbi.nlm.nih.gov/{c.pmid}/"} for c, _ in hits]
        content = question
        if hits:
            ctx = "\n".join(f'<source pmid="{c.pmid}">{c.text}</source>' for c, _ in hits)
            content = f"<sources>\n{ctx}\n</sources>\n\n{question}"
        if patient_context:
            content = f"<patient_context>\n{patient_context}\n</patient_context>\n\n{content}"

        if not self.llm.available:
            answer = self._offline(question, hits)
            self._remember(question, answer)
            yield answer
            return

        messages = [*self.history[-2 * self.max_turns:], {"role": "user", "content": content}]
        parts: list[str] = []
        try:
            for delta in self.llm.stream(SYSTEM[self.persona], messages, max_tokens=4000):
                parts.append(delta)
                yield delta
        except LLMUnavailable as exc:
            fallback = f"_(LLM unavailable: {exc})_\n\n" + self._offline(question, hits)
            parts = [fallback]
            yield fallback
        self._remember(question, "".join(parts))

    def ask(self, question: str, patient_context: str | None = None) -> str:
        return "".join(self.stream(question, patient_context))

    def _remember(self, q: str, a: str) -> None:
        self.history += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        self.history = self.history[-2 * self.max_turns:]

    @staticmethod
    def _offline(question: str, hits) -> str:
        if hits:
            return extractive_answer(question, hits)
        return ("The generative assistant is offline (no `ANTHROPIC_API_KEY` configured) and the PubMed knowledge "
                "base is empty. Build the knowledge base on the *PubMed RAG* page or configure an API key.")
