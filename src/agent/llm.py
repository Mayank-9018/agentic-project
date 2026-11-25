"""LLM Client interface supporting live Gemini Flash-Lite and deterministic Mock LLM for offline testing."""
from __future__ import annotations

import json
import logging
import re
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
    """Wrapper around Google Gemini API with fallback to deterministic mock mode."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
        mock_mode: bool = False,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.gemini_api_key
        self.model_id = model_id or settings.gemini_model_id
        self.mock_mode = mock_mode or not bool(self.api_key and self.api_key.strip())
        self._client: Any = None

        if not self.mock_mode:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                logger.warning("Could not initialize google.genai Client (%s). Defaulting to mock mode.", exc)
                self.mock_mode = True

    def plan_next_step(
        self,
        disruption_id: str,
        iteration: int,
        evidence: List[Dict[str, Any]],
        unresolved: List[str],
        tool_history: List[Dict[str, Any]],
    ) -> ToolCallDecision:
        """Decide what tools to call next or determine if evidence is sufficient."""
        if self.mock_mode:
            return self._mock_plan_next_step(disruption_id, iteration, evidence, tool_history)
        return self._live_plan_next_step(disruption_id, iteration, evidence, unresolved, tool_history)

    def _mock_plan_next_step(
        self,
        disruption_id: str,
        iteration: int,
        evidence: List[Dict[str, Any]],
        tool_history: List[Dict[str, Any]],
    ) -> ToolCallDecision:
        """Deterministic policy-driven reasoning for offline execution and automated tests."""
        called_tools = {t.get("tool_name") for t in tool_history}

        # Iteration 1: Inquire disruption details and find affected orders
        if iteration == 1:
            tools_to_call = []
            if "get_disruption_details" not in called_tools:
                tools_to_call.append({"tool_name": "get_disruption_details", "arguments": {"disruption_id": disruption_id}})
            if "find_affected_orders" not in called_tools:
                tools_to_call.append({"tool_name": "find_affected_orders", "arguments": {"disruption_id": disruption_id}})
            return ToolCallDecision(
                thought=f"Initial investigation: gathering ground truth disruption details and affected orders for {disruption_id}.",
                tool_calls=tools_to_call,
                is_investigation_complete=False,
                prompt_sent=f"[Deterministic Policy] disruption={disruption_id}, iteration={iteration}, evidence_count={len(evidence)}",
                raw_response=json.dumps({"tool_calls": tools_to_call, "is_investigation_complete": False}),
                llm_mode="mock",
            )

        # Iteration 2: Multi-hop Knowledge Graph topological tracing and machine/material checks
        if iteration == 2:
            tools_to_call = []
            # Check disruption details from evidence
            disr_data = next((e.get("raw_data") for e in evidence if e.get("source_name") == "get_disruption_details"), {})
            mach_id = disr_data.get("affected_machine_id")
            mat_id = disr_data.get("affected_material_id")
            scenario = disr_data.get("scenario", "")

            if "kg_disruption_impact" not in called_tools:
                tools_to_call.append({"tool_name": "kg_disruption_impact", "arguments": {"disruption_id": disruption_id}})

            if mach_id and "check_alternate_capacity" not in called_tools:
                tools_to_call.append({"tool_name": "check_alternate_capacity", "arguments": {"machine_id": mach_id}})

            if mat_id and "get_material_inventory" not in called_tools:
                tools_to_call.append({"tool_name": "get_material_inventory", "arguments": {"material_id": mat_id}})

            return ToolCallDecision(
                thought=f"Topological investigation: tracing KG impact paths and operational resource capacity for scenario '{scenario}'.",
                tool_calls=tools_to_call,
                is_investigation_complete=False,
            )

        # Iteration 3: Consult RAG procedural knowledge base for recovery guidelines & policy
        if iteration == 3:
            tools_to_call = []
            disr_data = next((e.get("raw_data") for e in evidence if e.get("source_name") == "get_disruption_details"), {})
            scenario = disr_data.get("scenario", "machine_breakdown")
            mach_id = disr_data.get("affected_machine_id")

            if mach_id and "rag_retrieve_procedures" not in called_tools:
                tools_to_call.append({"tool_name": "rag_retrieve_procedures", "arguments": {"machine_id": mach_id}})

            if "rag_retrieve_disruption_guidance" not in called_tools:
                tools_to_call.append({"tool_name": "rag_retrieve_disruption_guidance", "arguments": {"disruption_type": scenario}})

            return ToolCallDecision(
                thought="Procedural inquiry: retrieving SOP recovery protocols and rescheduling policies from local RAG.",
                tool_calls=tools_to_call,
                is_investigation_complete=False,
            )

        # Final Iteration: Evidence gathered across all 3 layers (Operational, KG, RAG)
        disr_data = next((e.get("raw_data") for e in evidence if e.get("source_name") == "get_disruption_details"), {})
        scenario = disr_data.get("scenario", "machine_breakdown")
        recommended_rule = "Forward ASAP" if scenario == "machine_breakdown" else "Minimize Setups"

        return ToolCallDecision(
            thought="Investigation complete: Sufficient multi-source evidence gathered across ground-truth tools, KG, and RAG.",
            tool_calls=[],
            is_investigation_complete=True,
            recommended_rule=recommended_rule,
            uncertainties=[
                "Actual shop-floor execution duration depends on final maintenance completion time.",
                "Material delivery arrival time from supplier remains subject to transit conditions.",
            ],
        )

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
        """Use the LLM to extract disruption parameters and identify any missing details without assuming."""
        if self.mock_mode:
            return self._mock_parse_disruption_input(user_prompt, factory_context)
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

    def _mock_parse_disruption_input(
        self,
        user_prompt: str,
        factory_context: Dict[str, Any],
    ) -> DisruptionIntakeResult:
        """Offline deterministic fallback for parsing disruption input without assumptions."""
        cleaned = user_prompt.strip()
        upper = cleaned.upper()
        lower = cleaned.lower()

        for did in factory_context.get("disruption_ids", []):
            if did.upper() in upper:
                return DisruptionIntakeResult(
                    explicit_disruption_id=did,
                    needs_clarification=False,
                    reasoning=f"Matched explicit disruption ID {did}.",
                )

        machines = factory_context.get("machines", [])
        materials = factory_context.get("materials", [])
        products = factory_context.get("products", [])

        mentioned_machine = next(
            (m["id"] for m in machines if m["id"].lower() in lower or m["name"].lower() in lower),
            None,
        )
        mentioned_material = next(
            (m["id"] for m in materials if m["id"].lower() in lower or m["name"].lower() in lower),
            None,
        )
        user_words = set(re.findall(r"[a-z0-9]+", lower))
        mentioned_product = next(
            (
                p["id"]
                for p in products
                if p["id"].lower() in lower
                or p["name"].lower() in lower
                or len(set(re.findall(r"[a-z0-9]+", p["name"].lower())) & user_words) >= 2
            ),
            None,
        )

        # Use word boundaries so 'circuit breaker' doesn't match 'break'
        is_surge = bool(re.search(r"\b(upsurge|surge|demand|rush|spike)\b", lower))
        is_material = bool(re.search(r"\b(material|shortage|stock|supply|inventory|missing)\b", lower))
        is_breakdown = bool(re.search(r"\b(breakdown|broke|broken|down|offline|fault|failed|malfunction)\b", lower))

        dtype: Optional[str] = None
        if is_surge:
            dtype = "demand_surge"
        elif is_material or (mentioned_material and not is_breakdown):
            dtype = "material_shortage"
        elif is_breakdown or mentioned_machine:
            dtype = "machine_breakdown"

        days_match = re.search(r"(\d+)\s*(?:day|days|d\b)", lower)
        days: Optional[int] = int(days_match.group(1)) if days_match else None

        missing: List[str] = []
        if not dtype:
            missing.append("disruption_type")
        if dtype == "machine_breakdown" and not mentioned_machine:
            missing.append("machine_id")
        if dtype == "material_shortage" and not mentioned_material:
            missing.append("material_id")
        if dtype in ("machine_breakdown", "material_shortage", "demand_surge") and days is None:
            missing.append("duration_days")

        if missing:
            return DisruptionIntakeResult(
                disruption_type=dtype,
                machine_id=mentioned_machine,
                material_id=mentioned_material,
                product_id=mentioned_product,
                duration_days=days,
                needs_clarification=True,
                missing_fields=missing,
                clarification_question="Please provide the missing details below so I can investigate without making assumptions.",
                reasoning=f"Detected type={dtype}, product={mentioned_product}, missing={missing}.",
            )

        return DisruptionIntakeResult(
            disruption_type=dtype,
            machine_id=mentioned_machine,
            material_id=mentioned_material,
            product_id=mentioned_product,
            duration_days=days,
            needs_clarification=False,
            reasoning=f"Extracted type={dtype}, machine={mentioned_machine}, material={mentioned_material}, product={mentioned_product}, days={days}.",
        )
