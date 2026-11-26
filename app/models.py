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

"""Pydantic schemas for the ambient expense-approval workflow."""

import datetime
import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ExpenseReport(BaseModel):
    """Validated expense report payload extracted from an incoming JSON event."""

    amount: float = Field(gt=0, description="Expense amount in USD (must be > 0)")
    submitter: str = Field(
        min_length=1, description="Identifier or email of the expense submitter"
    )
    category: str = Field(
        min_length=1, description="Expense category (e.g. meals, travel, software)"
    )
    description: str = Field(
        min_length=1, description="Business description of the expense"
    )
    date: str = Field(
        min_length=1, description="Expense date in ISO format (YYYY-MM-DD)"
    )

    @field_validator("amount")
    @classmethod
    def _validate_finite_amount(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("amount must be a finite number")
        return value

    @field_validator("submitter", "category", "description")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be blank")
        return stripped

    @field_validator("date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        stripped = value.strip()
        parsed = datetime.date.fromisoformat(stripped)
        return parsed.isoformat()


class RiskAnalysis(BaseModel):
    """Structured risk judgment produced by the LLM reviewer."""

    risk_level: Literal["low", "medium", "high"] = Field(
        description="Assessed risk tier for the expense report"
    )
    risk_factors: list[str] = Field(
        default_factory=list,
        description="Specific risk signals or anomalies identified in the expense",
    )
    summary: str = Field(
        min_length=1,
        description="Concise explanation of the risk assessment for the human approver",
    )


class ApprovalDecision(BaseModel):
    """Final structured outcome of the expense-approval workflow."""

    status: Literal["approved", "rejected"]
    approval_type: Literal["auto", "human", "validation_error"]
    amount: float | None = None
    submitter: str | None = None
    category: str | None = None
    description: str | None = None
    date: str | None = None
    llm_invoked: bool
    risk_analysis: RiskAnalysis | None = None
    reviewer_note: str | None = None
    error: str | None = None
    message: str
