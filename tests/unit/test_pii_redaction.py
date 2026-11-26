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

"""Tests for Scenario 2: High-value expense with PII in description (specs/expense-agent.md)."""

import json

from app.agent import parse_and_route, redact_ssn


def test_redact_ssn_patterns() -> None:
    """Verifies that various SSN formats are redacted to [REDACTED]."""
    assert redact_ssn("SSN: 123-45-6789") == "SSN: [REDACTED]"
    assert redact_ssn("My SSN is 123 45 6789 here") == "My SSN is [REDACTED] here"
    assert redact_ssn("No PII in this text") == "No PII in this text"


def test_scenario_2_high_value_expense_redacts_ssn_before_llm() -> None:
    """Scenario 2: High-value expense ($250) with an SSN in the description.

    Verifies:
    1. The SSN is redacted before the LLM reviewer sees it.
    2. The route selected is 'needs_review' (which routes to LLM review then human approval).
    """
    raw_ssn = "987-65-4321"
    payload = json.dumps(
        {
            "amount": 250.0,
            "submitter": "bob@example.com",
            "category": "services",
            "description": f"Contractor payment for services with SSN {raw_ssn}",
            "date": "2026-11-25",
        }
    )

    event = parse_and_route(payload)

    # Must route to needs_review (LLM review -> human approval)
    assert event.actions.route == "needs_review"

    # Must redact SSN in output passed to LLM reviewer
    output_data = event.output
    assert raw_ssn not in output_data["description"]
    assert "[REDACTED]" in output_data["description"]

    # Must also be redacted in workflow state for downstream human approval
    state_expense = event.actions.state_delta["expense_data"]
    assert raw_ssn not in state_expense["description"]
    assert "[REDACTED]" in state_expense["description"]
