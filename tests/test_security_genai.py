import base64
import os

import jwt
import pytest

from backend.app.core import crypto
from backend.app.core.security import Perm, create_token, decode_token, has_permission, password_policy_errors
from medpredict.genai.chatbot import MedicalAssistant, detect_red_flags
from medpredict.genai.llm import deidentify
from medpredict.genai.rag import Article, KnowledgeBase, MedicalRAG, parse_pubmed_xml
from medpredict.genai.reports import generate_report
from medpredict.ml.risk import DiseaseRisk, PatientRiskReport, Recommendation


def test_aes_gcm_roundtrip_and_tamper_detection():
    token = crypto.encrypt("Jeanne Martin")
    assert token.startswith("enc:v1:k1:") and "Jeanne" not in token
    assert crypto.decrypt(token) == "Jeanne Martin"
    assert crypto.encrypt("x") != crypto.encrypt("x")  # random nonce
    raw = bytearray(base64.b64decode(token.split(":", 3)[3]))
    raw[-1] ^= 1
    with pytest.raises(Exception):
        crypto.decrypt("enc:v1:k1:" + base64.b64encode(bytes(raw)).decode())


def test_key_rotation(monkeypatch):
    from medpredict.config import get_settings

    old = crypto.encrypt("secret")
    new_key = base64.b64encode(os.urandom(32)).decode()
    monkeypatch.setattr(get_settings(), "encryption_keys", f"k2:{new_key},{get_settings().encryption_keys}")
    crypto._keys.cache_clear()
    try:
        assert crypto.encrypt("secret").startswith("enc:v1:k2:")
        assert crypto.decrypt(old) == "secret"  # old ciphertexts still readable
    finally:
        monkeypatch.undo()
        crypto._keys.cache_clear()


def test_blind_index_is_deterministic():
    assert crypto.blind_index("mrn-001") == crypto.blind_index(" MRN-001 ")
    assert crypto.blind_index("a") != crypto.blind_index("b")


def test_jwt_types_and_rbac():
    access = create_token("u1", "clinician", "org1")
    refresh = create_token("u1", "clinician", "org1", kind="refresh")
    assert decode_token(access)["role"] == "clinician"
    with pytest.raises(jwt.InvalidTokenError):
        decode_token(refresh)  # refresh token cannot be used as access token
    assert has_permission("clinician", Perm.patients_read)
    assert not has_permission("researcher", Perm.patients_read)
    assert not has_permission("patient", Perm.predict)
    assert has_permission("admin", Perm.audit)
    assert password_policy_errors("short") and not password_policy_errors("G00d!Passw0rd-2026")


def test_deidentification():
    txt = deidentify("Patient: Marie Dupont, MRN: 12345, born 12/03/1961, tel 06 12 34 56 78, marie@mail.fr. HbA1c 6.4%, SBP 142 mmHg")
    for leak in ("Marie", "Dupont", "12345", "1961", "06 12", "marie@"):
        assert leak not in txt
    assert "6.4%" in txt and "142 mmHg" in txt  # clinical values preserved


def test_red_flags():
    assert "cardiac" in detect_red_flags("I have crushing chest pain since an hour")
    assert "suicide" in detect_red_flags("je veux mettre fin à ma vie")
    assert detect_red_flags("what is a normal HbA1c?") == []
    bot = MedicalAssistant(use_rag=False)
    assert "emergency" in bot.ask("Sudden weakness and slurred speech").lower()


@pytest.fixture
def kb(tmp_path):
    # Hand-written fixture documents (not real PubMed records) for offline retrieval tests.
    kb = KnowledgeBase(tmp_path / "kb.json")
    kb.add([
        Article("1", "Gradient boosting for diabetes risk", "We trained gradient boosting on HbA1c, BMI and age to predict incident type 2 diabetes. The model reached good discrimination.", "Test J", "2024"),
        Article("2", "U-Net segmentation of lung nodules", "A U-Net convolutional network segmented lung nodules on CT with a high Dice coefficient.", "Test J", "2023"),
        Article("3", "Statins and LDL cholesterol", "Statin therapy lowered LDL cholesterol and reduced cardiovascular events in a randomized trial.", "Test J", "2022"),
    ])
    return kb


def test_hybrid_retrieval_and_offline_rag(kb):
    hits = kb.search("lung nodule segmentation network", k=2)
    assert hits[0][0].pmid == "2"
    ans = MedicalRAG(kb).answer("Which model predicts type 2 diabetes from HbA1c?")
    assert ans.offline and "[PMID:1]" in ans.answer and ans.sources


def test_pubmed_xml_parser():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>42</PMID><Article><Journal><ISOAbbreviation>J Test</ISOAbbreviation>
    <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue></Journal><ArticleTitle>A title</ArticleTitle>
    <Abstract><AbstractText Label="METHODS">We did things.</AbstractText></Abstract>
    <AuthorList><Author><LastName>Curie</LastName><Initials>M</Initials></Author></AuthorList></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    a = parse_pubmed_xml(xml)[0]
    assert a.pmid == "42" and a.year == "2025" and a.abstract.startswith("METHODS:") and a.authors == ["Curie M"]


def test_report_template_offline():
    risk = PatientRiskReport(
        risks=[DiseaseRisk("diabetes", "Type 2 diabetes", 0.31, "high", True, 0.2, "lightgbm", 1,
                           [{"feature": "hba1c", "label": "HbA1c", "value": 6.3, "contribution": 0.12}])],
        recommendations=[Recommendation("Glycaemia", "Prediabetes range.", "routine", "ADA")], alerts=[])
    rep = generate_report({"age": 60, "hba1c": 6.3}, risk)
    assert rep["generated_by"] == "template"
    assert "Type 2 diabetes" in rep["markdown"] and "HbA1c" in rep["markdown"]
