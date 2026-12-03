# src/legal_assistant/quicktest.py
from .llm import make_client
from .settings import get_settings


def main() -> None:
    s = get_settings()
    resp = make_client(s).chat.completions.create(
        model=s.llm_model,
        messages=[{"role": "user", "content": "Dis bonjour en une phrase."}],
    )
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
