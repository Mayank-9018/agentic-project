"""LLM Client interface for live Google Gemini models."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, field_validator

from src.config import get_settings

logger = logging.getLogger(__name__)

VALID_DISPATCH_RULES = ("Forward ASAP", "Minimize Setups", "Backward from Due Date")


class ToolCallDecision(BaseModel):
    """Structured decision produced by the LLM indicating next tools to invoke or final reasoning."""
    thought: str = "Analyzing disruption impact."
    tool_calls: List[Dict[str, Any]] = []
    is_investigation_complete: bool = False
    recommended_rule: str = "Forward ASAP"
    uncertainties: List[str] = []
    prompt_sent: Optional[str] = None
    raw_response: Optional[str] = None
    llm_mode: str = "mock"

    @field_validator("recommended_rule", mode="before")
    @classmethod
    def _normalize_rule(cls, v: Any) -> str:
        if not v or not isinstance(v, str):
            return "Forward ASAP"
        cleaned = v.strip().lower()
        for valid in VALID_DISPATCH_RULES:
            if valid.lower() == cleaned:
                return valid
        if "setup" in cleaned or "minimize" in cleaned:
            return "Minimize Setups"
        if "backward" in cleaned or "due" in cleaned:
            return "Backward from Due Date"
        return "Forward ASAP"

    @field_validator("tool_calls", "uncertainties", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> List[Any]:
        return v if isinstance(v, list) else []

    @field_validator("is_investigation_complete", mode="before")
    @classmethod
    def _coerce_bool(cls, v: Any) -> bool:
        return bool(v) if v is not None else False


class DisruptionIntakeResult(BaseModel):
    """Structured interpretation of a user's plain-language disruption report."""
    disruption_type: Optional[str] = None  # "machine_breakdown" | "material_shortage" | "demand_surge" | None
    explicit_disruption_id: Optional[str] = None
    machine_id: Optional[str] = None
    material_id: Optional[str] = None
    product_id: Optional[str] = None
    duration_days: Optional[int] = None
    surge_fraction: Optional[float] = None
    needs_clarification: bool = False
    missing_fields: List[str] = []
    clarification_question: str = ""
    reasoning: str = ""
    prompt_sent: Optional[str] = None
    raw_response: Optional[str] = None

    @field_validator("missing_fields", mode="before")
    @classmethod
    def _coerce_missing(cls, v: Any) -> List[str]:
        return v if isinstance(v, list) else []

    @field_validator("needs_clarification", mode="before")
    @classmethod
    def _coerce_clarif(cls, v: Any) -> bool:
        return bool(v) if v is not None else False

    @field_validator("clarification_question", "reasoning", mode="before")
    @classmethod
    def _coerce_str(cls, v: Any) -> str:
        return v if isinstance(v, str) else ""


class LLMClient:
    """Wrapper around the live Google Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
    ):
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model_id = model_id or settings.gemini_model_id
        if not (self.api_key and self.api_key.strip()):
            raise ValueError(
                "GEMINI_API_KEY is required for live Gemini mode. "
                "Set GEMINI_API_KEY in your .env file or environment."
            )

        from google import genai
        self._client: Any = genai.Client(api_key=self.api_key)

    def plan_next_step(
        self,
        disruption_id: str,
        iteration: int,
        evidence: List[Dict[str, Any]],
        unresolved: List[str],
        tool_history: List[Dict[str, Any]],
    ) -> ToolCallDecision:
        """Decide what tools to call next or determine if evidence is sufficient."""
        return self._live_plan_next_step(disruption_id, iteration, evidence, unresolved, tool_history)

    def _live_plan_next_step(
        self,
        disruption_id: str,
        iteration: int,
        evidence: List[Dict[str, Any]],
        unresolved: List[str],
        tool_history: List[Dict[str, Any]],
    ) -> ToolCallDecision:
        """Query Gemini API with prompt and extract structured JSON response."""
        prompt = (
            f"You are an expert manufacturing production scheduling investigator.\n"
            f"Current disruption: {disruption_id}\n"
            f"Iteration: {iteration}\n"
            f"Current evidence count: {len(evidence)}\n"
            f"Unresolved questions: {unresolved}\n"
            f"Tool execution history: {[t.get('tool_name') for t in tool_history]}\n\n"
            f"Available tools (use format {{\"tool_name\": \"<name>\", \"arguments\": {{...}}}}):\n"
            f"- get_disruption_details(disruption_id)\n"
            f"- find_affected_orders(disruption_id)\n"
            f"- check_alternate_capacity(machine_id)\n"
            f"- get_material_inventory(material_id)\n"
            f"- kg_disruption_impact(disruption_id)\n"
            f"- kg_machine_impact(machine_id)\n"
            f"- kg_material_dependencies(material_id)\n"
            f"- rag_retrieve_disruption_guidance(disruption_type)\n\n"
            f"Valid values for 'recommended_rule' MUST be one of: {list(VALID_DISPATCH_RULES)}.\n"
            "Return valid JSON matching ToolCallDecision schema with keys: "
            "'thought' (string), 'tool_calls' (list), 'is_investigation_complete' (boolean), "
            "'recommended_rule' (string), 'uncertainties' (list of strings)."
        )
        response = self._client.models.generate_content(
            model=self.model_id,
            contents=prompt,
        )
        text = response.text or ""
        if "{" not in text or "}" not in text:
            raise ValueError(f"Gemini response did not contain valid JSON: {text[:200]}")

        json_str = text[text.find("{") : text.rfind("}") + 1]
        data = json.loads(json_str)
        data["prompt_sent"] = prompt
        data["raw_response"] = text
        data["llm_mode"] = "live_gemini"
        return ToolCallDecision(**data)

    def parse_disruption_input(
        self,
        user_prompt: str,
        factory_context: Dict[str, Any],
    ) -> DisruptionIntakeResult:
        """Use Gemini to extract disruption parameters and identify any missing details without assuming."""
        return self._live_parse_disruption_input(user_prompt, factory_context)

    def _live_parse_disruption_input(
        self,
        user_prompt: str,
        factory_context: Dict[str, Any],
    ) -> DisruptionIntakeResult:
        prompt = (
            "You are a manufacturing production scheduling assistant analyzing a shop-floor disruption report.\n"
            f"User message: {json.dumps(user_prompt)}\n\n"
            f"Factory Master Data:\n"
            f"- Machines: {json.dumps(factory_context.get('machines', []))}\n"
            f"- Materials: {json.dumps(factory_context.get('materials', []))}\n"
            f"- Products: {json.dumps(factory_context.get('products', []))}\n"
            f"- Known Disruption IDs (sample): {json.dumps(factory_context.get('disruption_ids', [])[:15])}\n\n"
            "Rules:\n"
            "1. Identify 'disruption_type' as one of: 'machine_breakdown', 'material_shortage', 'demand_surge', or null if unclear.\n"
            "   (Note: 'Miniature Circuit Breaker' is a Product, NOT a machine breakdown!)\n"
            "2. Extract 'explicit_disruption_id', 'machine_id', 'material_id', 'product_id', 'duration_days' (integer), "
            "'surge_fraction' (float, e.g. 0.25 for 25%) ONLY if explicitly stated or clearly matched to Master Data.\n"
            "3. NEVER guess or assume missing details! Check what is required:\n"
            "   - machine_breakdown requires: 'machine_id' and 'duration_days'.\n"
            "   - material_shortage requires: 'material_id' and 'duration_days'.\n"
            "   - demand_surge requires: 'duration_days'.\n"
            "   - If 'explicit_disruption_id' is provided, nothing is missing.\n"
            "4. If any required field is missing, set 'needs_clarification': true, list missing field names in 'missing_fields', "
            "and write a clear, helpful 'clarification_question' asking ONLY for the missing info.\n\n"
            "Return ONLY valid JSON matching keys: disruption_type, explicit_disruption_id, machine_id, material_id, "
            "product_id, duration_days, surge_fraction, needs_clarification, missing_fields, clarification_question, reasoning."
        )
        response = self._client.models.generate_content(
            model=self.model_id,
            contents=prompt,
        )
        text = response.text or ""
        if "{" not in text or "}" not in text:
            raise ValueError(f"Gemini intake response did not contain valid JSON: {text[:200]}")

        json_str = text[text.find("{") : text.rfind("}") + 1]
        data = json.loads(json_str)
        data["prompt_sent"] = prompt
        data["raw_response"] = text
        return DisruptionIntakeResult(**data)
