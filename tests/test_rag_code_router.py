from pathlib import Path

import numpy as np

from legal_assistant256.RAG import code_router
from legal_assistant256.RAG.code_router import CodeProfile, CodeRouter


def build_router():
    profiles = [
        CodeProfile(
            code_id="LEGITEXT111",
            code_title="Code civil",
            chunk_file="LEGITEXT111.jsonl",
            chunk_count=10,
            profile_text="Code civil\nLivre I",
        ),
        CodeProfile(
            code_id="LEGITEXT222",
            code_title="Code de la consommation",
            chunk_file="LEGITEXT222.jsonl",
            chunk_count=10,
            profile_text="Code de la consommation\nLivre II",
        ),
    ]
    return CodeRouter(
        profiles,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        encode_query=lambda query: (
            np.array([0.0, 1.0]) if "consommation" in query else np.array([1.0, 0.0])
        ),
        chunks_dir=Path("by_code"),
        index_dir=Path("indexes"),
        model_name="bge-m3",
        base_url="http://localhost:11434",
        timeout_s=120.0,
        api_key=None,
        min_similarity=0.35,
    )


def test_code_router_selects_the_single_nearest_profile():
    route = build_router().route("question sur la consommation")

    assert route.code_id == "LEGITEXT222"
    assert route.code_title == "Code de la consommation"
    assert route.similarity == 1.0


def test_code_router_can_route_a_precomputed_embedding():
    route = build_router().route_embedded(
        "question sur la consommation",
        np.array([0.0, 1.0]),
    )

    assert route.code_id == "LEGITEXT222"
    assert route.similarity == 1.0


def test_code_router_prioritizes_an_explicit_official_title():
    router = build_router()
    router._encode_query = lambda _query: np.array([0.0, 1.0])

    route = router.route("Dans le Code civil, que prévoit l'article 1240 ?")

    assert route.code_id == "LEGITEXT111"
    assert route.code_title == "Code civil"


def test_code_router_does_not_match_an_official_title_prefix():
    title_i = "Code général des impôts, annexe I"
    profiles = [
        CodeProfile(
            code_id="LEGITEXT111",
            code_title=title_i,
            chunk_file="LEGITEXT111.jsonl",
            chunk_count=1,
            profile_text=title_i,
        ),
        CodeProfile(
            code_id="LEGITEXT222",
            code_title="Code général des impôts, annexe II",
            chunk_file="LEGITEXT222.jsonl",
            chunk_count=1,
            profile_text="Code général des impôts, annexe II",
        ),
    ]
    router = CodeRouter(
        profiles,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        encode_query=lambda _query: np.array([0.0, 1.0]),
        chunks_dir=Path("by_code"),
        index_dir=Path("indexes"),
        model_name="bge-m3",
        base_url="http://localhost:11434",
        timeout_s=120.0,
        api_key=None,
        min_similarity=0.35,
    )

    route = router.route(title_i)

    assert route.code_id == "LEGITEXT111"


def test_code_router_loads_only_selected_code_and_reuses_its_retriever(monkeypatch):
    router = build_router()
    loaded = []
    marker = object()

    def fake_load(route, *_args, **_kwargs):
        loaded.append(route.code_id)
        return marker

    monkeypatch.setattr(code_router, "load_code_retriever", fake_load)

    route, retriever = router.select("question sur la consommation")
    _, cached_retriever = router.select("question sur la consommation")

    assert route.code_id == "LEGITEXT222"
    assert retriever is marker
    assert cached_retriever is marker
    assert loaded == ["LEGITEXT222"]
