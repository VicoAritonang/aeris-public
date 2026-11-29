from pydantic import BaseModel

from aeris.eval.report import validate_numbers
from aeris.llm.adapter import LLMClient, estimate_tokens
from aeris.llm.mock import ScriptedMock, tool_call_response
from aeris.llm.structured import is_strict_compatible, strictify
from aeris.logging import redact


def test_redaction():
    s = "key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 and gsk_ABCDEFGHIJKLMNOPQRSTUVWX12 and sk-or-v1-abcdefabcdefabcdefabcdef"
    r = redact(s)
    assert "ABCDEFGHIJ" not in r and "abcdefabcdef" not in r and r.count("<redacted>") == 3


def test_all_tool_schemas_strict_compatible():
    from aeris.agent.critic import CriticReview
    from aeris.tools.eda import VisualAnalysis
    from aeris.tools.registry import all_tools

    for name, t in all_tools().items():
        assert not is_strict_compatible(strictify(t.Input)), name
    for m in (VisualAnalysis, CriticReview):
        assert not is_strict_compatible(strictify(m))


def test_validate_numbers_removes_unsupported():
    ctx = {"holdout": {"f1": 0.9333}, "cv": 0.961}
    text = "The model reached an F1 of 0.933 on holdout. CV was 96.1%. It will reach 0.99 next year."
    out, removed = validate_numbers(text, ctx)
    assert "0.99" not in out and len(removed) == 1 and "96.1%" in out


def test_image_tokens_not_counted_as_text():
    big = "data:image/png;base64," + "A" * 400_000
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": big}}]}]
    assert estimate_tokens(msgs, None) < 2000


class Out(BaseModel):
    answer: str


def test_mock_llm_structured_and_tools():
    mock = ScriptedMock([{"role": "planner", "tool_calls": [{"name": "profile_dataset", "arguments": {}}]},
                         {"role": "summarizer", "json": {"answer": "ok"}}])
    c = LLMClient(mock=mock)
    r = c.call("planner", [{"role": "user", "content": "x"}], tools=[{"type": "function", "function": {"name": "profile_dataset"}}])
    assert r.tool_calls[0].name == "profile_dataset"
    r2 = c.call("summarizer", [{"role": "user", "content": "x"}], response_model=Out)
    assert r2.parsed.answer == "ok"
    assert tool_call_response([("a", {})])["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "a"


def test_budget_check_blocks():
    import pytest

    from aeris.llm.adapter import BudgetExhausted

    def check(cost):
        raise BudgetExhausted("x")

    c = LLMClient(mock=ScriptedMock([]), budget_check=check)
    with pytest.raises(BudgetExhausted):
        c.call("planner", [{"role": "user", "content": "x"}])


def test_empty_env_values_mean_unset(monkeypatch):
    # .env.example ships `AERIS_MAX_WORKERS=` and `AERIS_API_TOKEN=`; Docker passes them through as ""
    from aeris.config import Settings

    monkeypatch.setenv("AERIS_MAX_WORKERS", "")
    monkeypatch.setenv("AERIS_API_TOKEN", "")
    s = Settings()
    assert s.max_workers is None and s.api_token is None
