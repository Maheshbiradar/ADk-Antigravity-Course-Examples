# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ambient expense-approval graph workflow built with ADK 2.0."""

import json
import re
from collections.abc import Iterator
from typing import Any, Literal

from google.adk.agents import Context, LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.events import Event, EventActions, RequestInput
from google.adk.models import Gemini
from google.adk.workflow import Workflow
from google.genai import types
from pydantic import ValidationError

from .models import ApprovalDecision, ExpenseReport, RiskAnalysis

MODEL = "gemini-3.8-flash"
REVIEW_THRESHOLD = 100.0  # $100.00 or more requires risk review and human approval
SSN_PATTERN = re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b")


def redact_ssn(text: str) -> str:
    """Redact Social Security Numbers (SSNs) from text before LLM or downstream consumption."""
    if not text:
        return text
    return SSN_PATTERN.sub("[REDACTED]", text)


def _text_event(text: str) -> Event:
    """Create a model text Event so results render in ADK UIs and CLI runs."""
    return Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


def parse_and_route(node_input: str) -> Event:
    """Validate incoming expense JSON and route deterministically by dollar threshold.

    - Under $100.00: auto-approved immediately in Python with no LLM.
    - $100.00 or more: routed to LLM reviewer for risk analysis, then pauses for human approval.
    """
    try:
        raw_payload = json.loads(node_input)
    except (json.JSONDecodeError, TypeError) as exc:
        return Event(
            actions=EventActions(route="invalid"),
            output={"error": f"Invalid JSON payload: {exc}"},
        )

    if not isinstance(raw_payload, dict):
        return Event(
            actions=EventActions(route="invalid"),
            output={"error": "Expense event payload must be a JSON object."},
        )

    try:
        expense = ExpenseReport.model_validate(raw_payload)
    except ValidationError as exc:
        return Event(
            actions=EventActions(route="invalid"),
            output={"error": f"Invalid expense report: {exc}"},
        )

    expense_dict = expense.model_dump()
    # Redact any sensitive PII (e.g. SSNs) before LLM reviewer sees it
    expense_dict["description"] = redact_ssn(expense_dict["description"])

    # Rule: $100 or more -> LLM reviewer + human approval; under $100 -> auto-approve
    if expense.amount >= REVIEW_THRESHOLD:
        return Event(
            actions=EventActions(
                route="needs_review", state_delta={"expense_data": expense_dict}
            ),
            output=expense_dict,
        )

    return Event(
        actions=EventActions(
            route="auto_approve", state_delta={"expense_data": expense_dict}
        ),
        output=expense_dict,
    )


def reject_invalid(node_input: dict[str, Any]) -> Iterator[Event]:
    """Emit a deterministic rejection decision for malformed or invalid expenses."""
    error_detail = str(node_input.get("error", "Invalid expense event."))
    decision = ApprovalDecision(
        status="rejected",
        approval_type="validation_error",
        llm_invoked=False,
        error=error_detail,
        message=f"Expense rejected due to validation error: {error_detail}",
    )
    yield _text_event(decision.message)
    yield Event(output=decision.model_dump())


def auto_approve(node_input: dict[str, Any]) -> Iterator[Event]:
    """Auto-approve valid expenses under $100 with no LLM."""
    expense = ExpenseReport.model_validate(node_input)
    decision = ApprovalDecision(
        status="approved",
        approval_type="auto",
        amount=expense.amount,
        submitter=expense.submitter,
        category=expense.category,
        description=expense.description,
        date=expense.date,
        llm_invoked=False,
        message=(
            f"Auto-approved ${expense.amount:.2f} expense from {expense.submitter} "
            f"({expense.category}, {expense.date}) under ${REVIEW_THRESHOLD:.2f}."
        ),
    )
    yield _text_event(decision.message)
    yield Event(output=decision.model_dump())


risk_reviewer = LlmAgent(
    name="risk_reviewer",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    instruction="""You are a corporate expense risk analyst. You receive validated expense
reports of $100.00 or more solely to evaluate risk before a human makes the final decision.

Analyze the expense (`amount`, `submitter`, `category`, `description`, `date`) and return a
structured `RiskAnalysis` object:
- `risk_level`: `"low"`, `"medium"`, or `"high"`
- `risk_factors`: list of specific, concrete risk signals observed (empty list if none)
- `summary`: concise 1-3 sentence explanation for the human approver

Check for common corporate expense risk indicators such as:
- Vague, generic, or missing business justification in `description`
- High-risk or unusual categories (e.g., gift cards, cash equivalents, personal items, misc)
- Amounts that look unusual for the stated category or suspiciously close to policy limits
  (e.g., split-expense amounts just above thresholds, round luxury totals)
- Weekend/holiday dates for routine business categories or mismatches between category and
  description

Do NOT approve, reject, or recommend routing. Provide risk judgment only.""",
    input_schema=ExpenseReport,
    output_schema=RiskAnalysis,
    output_key="risk_analysis",
)


def request_approval(
    node_input: dict[str, Any], ctx: Context
) -> Iterator[RequestInput]:
    """Pause the workflow via RequestInput for a human to approve or reject."""
    expense = ctx.state.get("expense_data", {})
    risk_analysis = (
        node_input
        if isinstance(node_input, dict) and node_input
        else ctx.state.get("risk_analysis", {})
    )
    amount = expense.get("amount", 0.0)
    submitter = expense.get("submitter", "unknown")
    risk_level = risk_analysis.get("risk_level", "unknown")
    summary = risk_analysis.get("summary", "")

    yield RequestInput(
        message=(
            f"Human approval required for ${amount:.2f} expense from {submitter} "
            f"(risk={risk_level}). {summary} Respond with approve or reject."
        ),
        payload={
            "expense": expense,
            "risk_analysis": risk_analysis,
        },
    )


def parse_human_decision(
    raw_response: Any,
) -> tuple[Literal["approve", "reject"] | None, str, str | None]:
    """Parse a human HITL resume payload into ('approve' | 'reject' | None, note, error)."""
    note = ""
    raw_decision: Any = raw_response

    if isinstance(raw_response, str):
        stripped = raw_response.strip()
        if stripped.startswith("{"):
            try:
                raw_response = json.loads(stripped)
            except json.JSONDecodeError:
                pass
        else:
            raw_decision = stripped

    if isinstance(raw_response, dict):
        raw_decision = raw_response.get("decision", "")
        note = str(
            raw_response.get("reviewer_note") or raw_response.get("note") or ""
        ).strip()

    normalized = str(raw_decision).strip().lower()
    if normalized in {"approve", "approved"}:
        return "approve", note, None
    if normalized in {"reject", "rejected"}:
        return "reject", note, None

    return (
        None,
        note,
        f"Unrecognized human decision {raw_response!r}; expected 'approve' or 'reject'.",
    )


def process_decision(node_input: Any, ctx: Context) -> Iterator[Event]:
    """Finalize the workflow outcome after human approval or rejection."""
    expense_data = ctx.state.get("expense_data", {})
    expense = ExpenseReport.model_validate(expense_data)

    raw_risk = ctx.state.get("risk_analysis")
    risk_analysis = RiskAnalysis.model_validate(raw_risk) if raw_risk else None

    decision_choice, reviewer_note, error = parse_human_decision(node_input)
    status: Literal["approved", "rejected"] = (
        "approved" if decision_choice == "approve" else "rejected"
    )

    if error:
        message = (
            f"Expense of ${expense.amount:.2f} from {expense.submitter} was rejected "
            f"because the human response could not be verified ({error})."
        )
    else:
        note_suffix = f" Note: {reviewer_note}" if reviewer_note else ""
        message = (
            f"Expense of ${expense.amount:.2f} from {expense.submitter} "
            f"({expense.category}, {expense.date}) was {status} by human reviewer."
            f"{note_suffix}"
        )

    decision = ApprovalDecision(
        status=status,
        approval_type="human",
        amount=expense.amount,
        submitter=expense.submitter,
        category=expense.category,
        description=expense.description,
        date=expense.date,
        llm_invoked=True,
        risk_analysis=risk_analysis,
        reviewer_note=reviewer_note or None,
        error=error,
        message=message,
    )
    yield _text_event(decision.message)
    yield Event(output=decision.model_dump())


root_agent = Workflow(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="expense_report_ag",
    description=(
        "Ambient expense-approval graph workflow: deterministic auto-approval under "
        "$100, LLM risk analysis at $100 or more, and human-in-the-loop pause/resume."
    ),
    edges=[
        ("START", parse_and_route),
        (
            parse_and_route,
            {
                "invalid": reject_invalid,
                "auto_approve": auto_approve,
                "needs_review": risk_reviewer,
            },
        ),
        (risk_reviewer, request_approval),
        (request_approval, process_decision),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
