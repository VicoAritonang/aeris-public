"""Live Decisions API checks for Jev 1.13 / 1.14 (network + OPENROUTER_API_KEY; ~$0.0001 per run)."""

import pytest

from aeris.jev.client import JevClient, Question

pytestmark = pytest.mark.live

QS = {
    "sentiment": Question(type="score", instructions="How positive is the review? 1 = very negative, 10 = very positive",
                          criteria=[str(i) for i in range(1, 11)]),
    "topic": Question(type="choice", instructions="Main topic of the review",
                      criteria={"food": "taste or quality of food", "service": "staff, waiting time"}),
    "would_return": Question(type="noul", instructions="Does the reviewer say they would come back?"),
}


@pytest.mark.parametrize("model", ["typesafe/jev-1.14", "typesafe/jev-1.13"])
def test_decisions_api_shapes(model):
    if not JevClient.configured():
        pytest.skip("OPENROUTER_API_KEY not set")
    cli = JevClient(models=[model])
    neg = cli.decide({"review": "The food was cold and the waiter ignored us for 40 minutes."}, QS)
    pos = cli.decide({"review": "Absolutely loved it, will come back! Staff were lovely."}, QS)
    assert neg.answers["sentiment"].value < 3 < 7 < pos.answers["sentiment"].value  # type: ignore[operator]
    assert pos.answers["topic"].value == "service"
    assert neg.answers["would_return"].value < 0.5 < pos.answers["would_return"].value  # type: ignore[operator]
    assert 0 < cli.total_cost < 0.01
