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

"""Unit tests for the deterministic threshold edge condition and input validation."""

import json

from app.agent import parse_and_route


def _make_payload(amount: float) -> str:
    return json.dumps(
        {
            "amount": amount,
            "submitter": "alice@example.com",
            "category": "travel",
            "description": "Train ticket",
            "date": "2026-11-20",
        }
    )


def test_threshold_under_100_auto_approves() -> None:
    """Under $100 must route to auto_approve."""
    event = parse_and_route(_make_payload(99.99))
    assert event.actions.route == "auto_approve"


def test_threshold_100_or_more_requires_review() -> None:
    """$100.00 exactly or more must route to needs_review."""
    event_100 = parse_and_route(_make_payload(100.00))
    assert event_100.actions.route == "needs_review"

    event_above = parse_and_route(_make_payload(100.01))
    assert event_above.actions.route == "needs_review"


def test_invalid_and_non_positive_amounts_rejected() -> None:
    """Amounts <= 0 or invalid schema must route to invalid."""
    event_zero = parse_and_route(_make_payload(0.00))
    assert event_zero.actions.route == "invalid"

    event_negative = parse_and_route(_make_payload(-15.50))
    assert event_negative.actions.route == "invalid"
