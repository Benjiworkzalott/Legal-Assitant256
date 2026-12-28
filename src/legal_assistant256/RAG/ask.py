import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

from ..llm import complete_structured
from ..settings import Settings
from .chunk import Chunk
from .retrieve import HybridRetriever, SearchHit

NO_SOURCE_MESSAGE = "Je n’ai trouvé aucune source juridique suffisamment fiable pour répondre."
INSUFFICIENT_SOURCE_MESSAGE = (
    "Les sources retrouvées ne permettent pas de répondre de manière fiable."
)
DISCLAIMER = "Information juridique générale, pas un conseil juridique."
DEFAULT_PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "ask.md"


class GroundedClaim(BaseModel):
    text: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class GroundedAnswer(BaseModel):
    answerable: bool
    claims: list[GroundedClaim] = Field(default_factory=list)

    @model_validator(mode="after")
    def claims_match_answerability(self) -> "GroundedAnswer":
        if self.answerable and not self.claims:
            raise ValueError("An answerable response must contain at least one claim")
        if not self.answerable and self.claims:
            raise ValueError("An unanswerable response must not contain claims")
        return self


@dataclass(frozen=True)
class AskResponse:
    answer: str
    sources: list[Chunk]
    prompt_version: str | None
    llm_metadata: dict[str, int | float] | None


def _load_prompt(path: Path) -> tuple[str, str]:
    content = path.read_text(encoding="utf-8")
    version, separator, prompt = content.partition("\n")
    if not separator or not version.startswith("version: "):
        raise ValueError(f"Prompt must start with a 'version: ...' line: {path}")
    version = version.removeprefix("version: ").strip()
    if not version or not prompt.strip():
        raise ValueError(f"Prompt version and body must not be empty: {path}")
    return version, prompt.strip()


def _format_claims(claims: list[GroundedClaim], by_article: dict[str, SearchHit]) -> str:
    rendered = []
    for claim in claims:
        citations = []
        for source_id in dict.fromkeys(claim.source_ids):
            if source_id not in by_article:
                raise ValueError(f"Model cited an article that was not retrieved: {source_id}")
            citations.append(by_article[source_id].citation)
        rendered.append(f"- {claim.text} ({'; '.join(citations)})")
    return "\n".join(rendered)


def ask_question(
    question: str,
    retriever: HybridRetriever,
    client: OpenAI,
    settings: Settings,
    prompt_path: Path = DEFAULT_PROMPT_PATH,
    top_k: int = 5,
    code_title: str | None = "Code de la consommation",
    as_of: date | None = None,
) -> AskResponse:
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty")

    hits = retriever.retrieve(question, top_k=top_k, code_title=code_title, as_of=as_of)
    if not hits:
        return AskResponse(
            answer=f"{NO_SOURCE_MESSAGE}\n\n{DISCLAIMER}",
            sources=[],
            prompt_version=None,
            llm_metadata=None,
        )

    prompt_version, system_prompt = _load_prompt(prompt_path)
    by_article: dict[str, SearchHit] = {}
    chunks_by_article: dict[str, list[str]] = {}
    for hit in hits:
        by_article.setdefault(hit.chunk.article_id, hit)
        chunks_by_article.setdefault(hit.chunk.article_id, []).append(hit.chunk.text)
    sources = json.dumps(
        [
            {
                "source_id": article_id,
                "citation": by_article[article_id].citation,
                "excerpts": excerpts,
            }
            for article_id, excerpts in chunks_by_article.items()
        ],
        ensure_ascii=False,
        indent=2,
    )
    user_prompt = f"Question:\n{question}\n\nRetrieved legal sources:\n{sources}"
    completion, metadata = complete_structured(
        client=client,
        model=settings.llm_model,
        system=system_prompt,
        user=user_prompt,
        schema=GroundedAnswer,
        reasoning_effort=settings.llm_reasoning_effort,
    )
    if not completion.answerable:
        answer = INSUFFICIENT_SOURCE_MESSAGE
    else:
        answer = _format_claims(completion.claims, by_article)
    return AskResponse(
        answer=f"{answer}\n\n{DISCLAIMER}",
        sources=[hit.chunk for hit in hits],
        prompt_version=prompt_version,
        llm_metadata=metadata,
    )
