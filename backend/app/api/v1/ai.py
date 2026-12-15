"""Medical imaging inference and generative AI (assistant, PubMed RAG)."""

from __future__ import annotations

import base64
import hashlib
import io
import json

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.app.api.deps import CurrentUser, get_current_user, get_patient_scoped, require
from backend.app.core.cache import rate_limited
from backend.app.core.security import Perm
from backend.app.db.base import get_db
from backend.app.db.models import Alert, ImagingStudy
from backend.app.schemas import ChatRequest, RAGBuildRequest, RAGRequest
from backend.app.services import imaging_service, patient_features, risk_engine
from medpredict.genai.chatbot import MedicalAssistant
from medpredict.genai.rag import KnowledgeBase, MedicalRAG

router = APIRouter(tags=["imaging & generative AI"])
MAX_IMAGE_BYTES = 50 * 1024 * 1024


def _png(arr: np.ndarray, cmap: str | None = None) -> str:
    from PIL import Image

    a = np.clip(arr, 0, 1)
    if cmap == "jet":  # simple jet colormap without matplotlib
        rgb = np.stack([np.clip(1.5 - abs(4 * a - 3), 0, 1), np.clip(1.5 - abs(4 * a - 2), 0, 1), np.clip(1.5 - abs(4 * a - 1), 0, 1)], -1)
        img = Image.fromarray((rgb * 255).astype(np.uint8))
    else:
        img = Image.fromarray((a * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@router.post("/imaging/analyze")
async def analyze_image(
    file: UploadFile = File(...), patient_id: str | None = Form(None),
    db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.imaging)),
):
    svc = imaging_service()
    if not svc.ready:
        raise HTTPException(503, "Imaging models not trained — run scripts/train_all.py --imaging")
    raw = await file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image larger than 50 MB")
    if patient_id:
        get_patient_scoped(patient_id, db, user)
    try:
        res = svc.analyse(raw, file.filename or "")
    except Exception as exc:
        raise HTTPException(422, f"Could not read image: {exc}") from exc
    db.add(ImagingStudy(patient_id=patient_id, user_id=user.id, modality=res.meta.get("Modality", "OT"),
                        filename_sha256=hashlib.sha256(raw).hexdigest(), result=res.to_dict()))
    if patient_id and res.label == "lesion" and res.probability > 0.8:
        db.add(Alert(patient_id=patient_id, severity="warning", source="imaging",
                     message=f"Imaging AI: suspected lesion (p={res.probability:.2f}, area {res.lesion_area_px}px) — radiologist review required"))
    return {**res.to_dict(), "image_png": _png(res.image), "heatmap_png": _png(res.heatmap, "jet"), "mask_png": _png(res.mask),
            "disclaimer": "AI triage aid — not a radiological diagnosis."}


@router.post("/genai/chat", summary="Streaming medical assistant (text/plain chunks)")
def chat(body: ChatRequest, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.genai))):
    if rate_limited(f"chat:{user.id}", limit=30, window=60):
        raise HTTPException(429, "Chat rate limit exceeded")
    context = None
    if body.patient_id:
        p = get_patient_scoped(body.patient_id, db, user)
        feats = patient_features(db, p)
        risks = risk_engine().predict(feats, explain=False)
        context = json.dumps({"features": feats, "risks": {r.disease: round(r.probability, 3) for r in risks.risks}}, default=str)
    persona = "patient" if user.role == "patient" else "clinician"
    bot = MedicalAssistant(persona=persona, use_rag=body.use_rag)
    bot.history = [m for m in body.history if m.get("role") in ("user", "assistant")][-20:]
    return StreamingResponse(bot.stream(body.message, context), media_type="text/plain; charset=utf-8")


@router.post("/genai/rag/search")
def rag_search(body: RAGRequest, _: CurrentUser = Depends(get_current_user)):
    kb = KnowledgeBase()
    return [{"pmid": c.pmid, "title": c.title, "score": round(s, 4), "text": c.text} for c, s in kb.search(body.question, body.k)]


@router.post("/genai/rag/answer")
def rag_answer(body: RAGRequest, _: CurrentUser = Depends(require(Perm.genai))):
    ans = MedicalRAG().answer(body.question, body.k)
    return {"answer": ans.answer, "sources": ans.sources, "offline": ans.offline}


@router.post("/genai/rag/build", status_code=201)
def rag_build(body: RAGBuildRequest, _: CurrentUser = Depends(require(Perm.rag_admin))):
    kb = KnowledgeBase()
    added = kb.build_from_pubmed(body.queries, body.per_query)
    return {"added": added, "articles": len(kb.articles), "chunks": len(kb.chunks)}
