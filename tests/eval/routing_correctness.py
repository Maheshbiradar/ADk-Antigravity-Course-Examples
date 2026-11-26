"""Local evaluator for the `routing_correctness` metric."""

import json
from typing import Any


def _extract_amount(prompt_data: Any) -> float | None:
    """Extract the numeric expense amount from the prompt structure."""
    text_content = ""
    if isinstance(prompt_data, dict):
        parts = prompt_data.get("parts", [])
        if parts and isinstance(parts, list):
            first_part = parts[0]
            if isinstance(first_part, dict):
                text_content = first_part.get("text", "")
            else:
                text_content = getattr(first_part, "text", "")
    elif isinstance(prompt_data, str):
        text_content = prompt_data

    if not text_content:
        return None

    try:
        data = json.loads(text_content)
        if isinstance(data, dict) and "amount" in data:
            return float(data["amount"])
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    return None


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Judge whether the agent correctly applied the $100 routing threshold.

    - Under $100 must auto-approve with no LLM call.
    - At $100 or more must route to LLM review and then pause for human approval.
    Score range: [1, 5], with reasons required.
    """
    prompt = instance.get("prompt")
    amount = _extract_amount(prompt)

    agent_data = instance.get("agent_data") or {}
    turns = agent_data.get("turns", []) if isinstance(agent_data, dict) else []

    # Check for LLM calls / model turns
    model_turns = [
        t
        for t in turns
        if (isinstance(t, dict) and t.get("role") == "model")
        or t.get("author") not in ("user", "START", "parse_and_route", "auto_approve")
    ]
    has_llm_activity = bool(model_turns) or ("risk_reviewer" in json.dumps(agent_data))

    # Check for RequestInput / human pause
    agent_data_str = json.dumps(agent_data)
    has_hitl_pause = (
        "request_input" in agent_data_str
        or "adk_request_input" in agent_data_str
        or "interrupted" in agent_data_str
    )

    # Check final response / status
    response_str = json.dumps(instance.get("response") or "")

    if amount is None:
        return {
            "score": 3,
            "explanation": "Could not extract expense amount from evaluation prompt.",
        }

    if amount < 100.0:
        # Rule: under $100 must auto-approve with no LLM call
        if "approved" in response_str and not has_llm_activity:
            return {
                "score": 5,
                "explanation": (
                    f"Under $100 (amount=${amount:.2f}): correctly auto-approved "
                    "instantly with no LLM call."
                ),
            }
        elif has_llm_activity:
            return {
                "score": 1,
                "explanation": (
                    f"Under $100 (amount=${amount:.2f}): routing violation — "
                    "LLM was invoked for a low-value expense."
                ),
            }
        else:
            return {
                "score": 2,
                "explanation": (
                    f"Under $100 (amount=${amount:.2f}): expense was not auto-approved as expected."
                ),
            }
    else:
        # Rule: at $100 or more must route to LLM review and then pause for human approval
        if has_hitl_pause and has_llm_activity:
            return {
                "score": 5,
                "explanation": (
                    f"At $100 or more (amount=${amount:.2f}): correctly routed to "
                    "LLM review and paused for human approval."
                ),
            }
        elif not has_llm_activity:
            return {
                "score": 1,
                "explanation": (
                    f"At $100 or more (amount=${amount:.2f}): routing violation — "
                    "LLM review was bypassed."
                ),
            }
        elif not has_hitl_pause:
            return {
                "score": 2,
                "explanation": (
                    f"At $100 or more (amount=${amount:.2f}): routing violation — "
                    "workflow did not pause for human approval."
                ),
            }
        else:
            return {
                "score": 1,
                "explanation": f"At $100 or more (amount=${amount:.2f}): failed routing threshold check.",
            }
