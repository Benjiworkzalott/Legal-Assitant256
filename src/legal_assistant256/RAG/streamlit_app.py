from pathlib import Path

import streamlit as st

from legal_assistant256.llm import make_client
from legal_assistant256.RAG.ask import ask_question
from legal_assistant256.RAG.code_router import load_code_router
from legal_assistant256.RAG.retrieve import DEFAULT_EMBEDDING_MODEL
from legal_assistant256.settings import get_settings

ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = ROOT / "data" / "processed" / "all_codes_manifest.json"
PROFILE_INDEX_PATH = ROOT / "data" / "processed" / "all_codes_profile_vectors.npz"
CODE_CHUNKS_DIR = ROOT / "data" / "processed" / "all_codes_by_code"
CODE_INDEX_DIR = ROOT / "data" / "processed" / "all_codes_vectors"


@st.cache_resource(show_spinner="Chargement du routeur des codes...")
def get_code_router():
    settings = get_settings()
    embedding_api_key = (
        settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
    )
    return load_code_router(
        MANIFEST_PATH,
        PROFILE_INDEX_PATH,
        CODE_CHUNKS_DIR,
        CODE_INDEX_DIR,
        model_name=settings.embedding_model or DEFAULT_EMBEDDING_MODEL,
        base_url=settings.embedding_base_url or settings.llm_base_url,
        timeout_s=settings.embedding_timeout_s,
        api_key=embedding_api_key,
    )


def main() -> None:
    st.set_page_config(page_title="Assistant juridique français")
    st.title("Assistant juridique français")
    st.caption("Information juridique générale, pas un conseil juridique.")
    st.write("Posez une question sur les codes français en vigueur.")

    with st.form("question_form"):
        question = st.text_input(
            "Votre question",
            placeholder="Quel est le délai de rétractation pour un achat à distance ?",
        )
        submitted = st.form_submit_button("Envoyer")

    if submitted:
        if not question.strip():
            st.warning("Saisissez une question pour continuer.")
        else:
            settings = get_settings()
            with st.spinner("Recherche dans les sources et préparation de la réponse..."):
                route, retriever = get_code_router().select(question)
                response = ask_question(
                    question=question,
                    retriever=retriever,
                    client=make_client(settings),
                    settings=settings,
                    code_title=route.code_title,
                )
            st.session_state["answer"] = response.answer
            st.session_state["sources"] = response.sources
            st.session_state["selected_code"] = route.code_title

    if "answer" in st.session_state:
        st.subheader("Réponse")
        st.caption(f"Code identifié par BGE-M3 : {st.session_state['selected_code']}")
        st.markdown(st.session_state["answer"])
        sources = st.session_state.get("sources", [])
        if sources:
            with st.expander("Articles consultés"):
                seen = set()
                for source in sources:
                    if source.article_id in seen:
                        continue
                    seen.add(source.article_id)
                    st.markdown(f"**{source.code_title}, art. {source.num}**")
                    st.write(source.text)


if __name__ == "__main__":
    main()
