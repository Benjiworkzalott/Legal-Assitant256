from types import SimpleNamespace as NS


class FakeClient:
    """Mimics client.chat.completions.create and returns canned replies in order."""

    def __init__(self, replies, usage=True):
        self.replies, self.calls, self.usage = list(replies), [], usage
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        # copy messages: complete_structured mutates the same list on retry
        self.calls.append(dict(kw, messages=list(kw["messages"])))
        u = NS(prompt_tokens=10, completion_tokens=5) if self.usage else None
        return NS(choices=[NS(message=NS(content=self.replies.pop(0)))], usage=u)
