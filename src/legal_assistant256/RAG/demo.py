import argparse
from datetime import date
from pathlib import Path

from ..settings import get_settings
from .ask import DISCLAIMER, NO_SOURCE_MESSAGE, ask_question
from .code_router import load_code_router
from .retrieve import DEFAULT_EMBEDDING_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed in-force French legal codes")
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/all_codes_manifest.json")
    )
    parser.add_argument(
        "--code-chunks-dir", type=Path, default=Path("data/processed/all_codes_by_code")
    )
    parser.add_argument("--index-dir", type=Path, default=Path("data/processed/all_codes_vectors"))
    parser.add_argument(
        "--profile-index",
        type=Path,
        default=Path("data/processed/all_codes_profile_vectors.npz"),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--code", help="Restrict retrieval to one exact code title")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama URL; defaults to LEGAL_EMBEDDING_BASE_URL or the chat endpoint",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Generate a source-grounded response using the configured chat model",
    )
    args = parser.parse_args()

    settings = get_settings()
    embedding_api_key = (
        settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
    )
    code_router = load_code_router(
        args.manifest,
        args.profile_index,
        args.code_chunks_dir,
        args.index_dir,
        model_name=args.model or settings.embedding_model or DEFAULT_EMBEDDING_MODEL,
        base_url=args.base_url or settings.embedding_base_url or settings.llm_base_url,
        timeout_s=settings.embedding_timeout_s,
        api_key=embedding_api_key,
    )
    route, retriever = code_router.select(args.question, code_title=args.code)
    if route.similarity is None:
        print(f"Code sélectionné : {route.code_title}")
    else:
        print(f"Code identifié par BGE-M3 : {route.code_title} (similarité={route.similarity:.3f})")

    if args.answer:
        from ..llm import make_client

        response = ask_question(
            question=args.question,
            retriever=retriever,
            client=make_client(settings),
            settings=settings,
            top_k=args.top_k,
            code_title=route.code_title,
            as_of=args.as_of,
        )
        print(response.answer)
        if response.prompt_version:
            print(f"\nPrompt: {response.prompt_version}")
        return

    hits = retriever.retrieve(
        args.question,
        top_k=args.top_k,
        code_title=route.code_title,
        as_of=args.as_of,
    )
    if not hits:
        print(f"{NO_SOURCE_MESSAGE}\n\n{DISCLAIMER}")
        return
    for hit in hits:
        print(f"[{hit.citation}] similarity={hit.similarity:.3f}")
        print(hit.chunk.text)
        print()


if __name__ == "__main__":
    main()
