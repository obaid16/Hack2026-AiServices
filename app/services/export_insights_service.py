import json
from typing import Any
from pydantic import BaseModel, Field
from app.config import Settings
from app.core.errors import AIServiceError
from app.providers.llm.openai_client import (
    OpenAIResult,
    classify_openai_error,
    get_openai_client,
)


class ExportInsightsRequest(BaseModel):
    filters: dict[str, Any] = Field(default_factory=dict)
    keyMetrics: dict[str, Any] = Field(default_factory=dict)
    shipmentStats: dict[str, Any] = Field(default_factory=dict)
    costStats: dict[str, Any] = Field(default_factory=dict)
    documentationStats: dict[str, Any] = Field(default_factory=dict)
    complianceStats: dict[str, Any] = Field(default_factory=dict)
    productMarketStats: dict[str, Any] = Field(default_factory=dict)
    operationalStats: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[dict[str, Any]] = Field(default_factory=list)
    dataLimitations: list[str] = Field(default_factory=list)


class LLMInsightsCategoryNotes(BaseModel):
    shipmentCommentary: str = ""
    costCommentary: str = ""
    documentationCommentary: str = ""
    complianceCommentary: str = ""
    productCommentary: str = ""
    operationalCommentary: str = ""


class LLMInsightsResponseSchema(BaseModel):
    executiveSummary: str = ""
    categoryCommentaries: LLMInsightsCategoryNotes = Field(default_factory=LLMInsightsCategoryNotes)
    prioritizedActions: list[str] = Field(default_factory=list)
    additionalDataLimitations: list[str] = Field(default_factory=list)


def _sanitize_text(text: Any) -> str:
    return (
        str(text or "")
        .replace("<UNTRUSTED_METRICS>", "[TAG_REMOVED]")
        .replace("</UNTRUSTED_METRICS>", "[/TAG_REMOVED]")
    )


def _build_usage(result: OpenAIResult | None, settings: Settings, provider_used: str) -> dict[str, Any]:
    return {
        "provider": provider_used,
        "model": (result.model if result is not None else settings.active_llm_model)
        if provider_used in ("openai", "gemini")
        else None,
        "inputTokens": result.input_tokens if result is not None else 0,
        "outputTokens": result.output_tokens if result is not None else 0,
        "totalTokens": result.total_tokens if result is not None else 0,
        "costKnown": False,
    }


def _build_deterministic_actions(payload: ExportInsightsRequest) -> list[str]:
    actions: list[str] = []
    ship = payload.shipmentStats or {}
    doc = payload.documentationStats or {}
    cmp_s = payload.complianceStats or {}
    ops = payload.operationalStats or {}

    if (ship.get("delayedShipments") or 0) > 0:
        actions.append(
            f"Investigate {ship['delayedShipments']} delayed shipment(s) and review recurring delays on affected destination lanes."
        )
    if (doc.get("failedValidationRuns") or 0) > 0 or (doc.get("topMissingFields") or []):
        actions.append(
            "Address recurring document missing fields and failed validation runs before customs submission."
        )
    if (cmp_s.get("verificationRequiredCount") or 0) > 0:
        actions.append(
            f"Resolve {cmp_s['verificationRequiredCount']} VERIFICATION_REQUIRED compliance assessment check(s) via official customs portals."
        )
    if (ops.get("pendingApprovalsTotal") or 0) > 0:
        actions.append(
            f"Clear {ops['pendingApprovalsTotal']} pending human approval(s) across quotations, documents, HS classifications, and validations."
        )
    for anom in payload.anomalies[:3]:
        if anom.get("recommendedAction") and anom["recommendedAction"] not in actions:
            actions.append(anom["recommendedAction"])

    if not actions:
        actions.append(
            "Continue recording shipments, cost estimates, document analyses, and compliance checks to build deeper trend baselines."
        )
    return actions


async def generate_export_insights_ai(payload: ExportInsightsRequest, settings: Settings) -> dict[str, Any]:
    """
    Phase 8 AI Export Insights service.
    Synthesizes pre-aggregated authorized database metrics and statistical anomalies using the
    centralized OpenAI Responses API client without fabricating metrics, costs, or external demand.
    """
    km = payload.keyMetrics or {}
    total_records = int(
        (km.get("totalShipments") or 0)
        + (km.get("totalOrders") or 0)
        + (km.get("totalQuotations") or 0)
        + (km.get("totalCostEstimates") or 0)
        + (km.get("totalDocumentAnalyses") or 0)
        + (km.get("totalValidationRuns") or 0)
        + (km.get("totalComplianceAssessments") or 0)
    )

    limitations = list(dict.fromkeys([str(x) for x in (payload.dataLimitations or []) if str(x).strip()]))
    if total_records == 0:
        msg = "Insufficient company transaction data found for the selected filters to compute historical performance trends."
        if msg not in limitations:
            limitations.append(msg)

    actions = _build_deterministic_actions(payload)

    ship_commentary = (
        f"Tracked {payload.shipmentStats.get('totalShipments', 0)} shipment(s): "
        f"{payload.shipmentStats.get('completedShipments', 0)} completed, "
        f"{payload.shipmentStats.get('pendingShipments', 0)} pending, "
        f"{payload.shipmentStats.get('delayedShipments', 0)} delayed."
    )
    cost_commentary = (
        f"Evaluated {payload.costStats.get('totalCostEstimates', 0)} landed cost estimate(s) across "
        f"{len(payload.costStats.get('currencyExposure', []))} currency group(s) without inventing FX conversions."
    )
    doc_commentary = (
        f"Analyzed {payload.documentationStats.get('totalAnalyses', 0)} Phase 5 document analysis run(s) and "
        f"{payload.documentationStats.get('totalValidationRuns', 0)} validation run(s) "
        f"({payload.documentationStats.get('failedValidationRuns', 0)} failed)."
    )
    cmp_commentary = (
        f"Reviewed {payload.complianceStats.get('totalAssessments', 0)} compliance assessment(s); "
        f"{payload.complianceStats.get('verificationRequiredCount', 0)} flagged verification gaps or regulatory warnings."
    )
    prod_commentary = (
        f"Tracked {len(payload.productMarketStats.get('topProducts', []))} active product(s) and "
        f"{len(payload.productMarketStats.get('destinationDistribution', []))} destination market(s) from internal records."
    )
    ops_commentary = (
        f"Identified {payload.operationalStats.get('pendingApprovalsTotal', 0)} pending approval item(s) and "
        f"{payload.operationalStats.get('openValidationFindings', 0)} unresolved validation finding(s)."
    )

    executive_summary = (
        f"Deterministic business intelligence across {total_records} aggregated operational record(s): "
        f"{ship_commentary} {doc_commentary} {len(payload.anomalies)} statistical anomaly indicator(s) detected."
    )

    provider_used = "deterministic_analytics"
    model_used: str | None = None
    usage_metrics = _build_usage(None, settings, provider_used)
    fallback_used = False
    fallback_reason: str | None = None

    if settings.openai_configured and total_records > 0:
        try:
            client = get_openai_client(settings)
            sys_prompt = (
                "You are ExportMate BI & Operations Insights Analyst.\n"
                "Analyze ONLY the sanitized aggregated metrics provided in <UNTRUSTED_METRICS>.\n"
                "CRITICAL RULES:\n"
                "1. NEVER invent numbers, shipment counts, costs, exchange rates, or external market demand statistics.\n"
                "2. Clearly separate calculated metrics from your operational interpretation.\n"
                "3. Do not treat small-sample noise as a statistical trend; cite exact counts from the metrics.\n"
                "Respond ONLY as valid JSON matching: "
                '{"executiveSummary": string, "categoryCommentaries": {"shipmentCommentary": string, "costCommentary": string, "documentationCommentary": string, "complianceCommentary": string, "productCommentary": string, "operationalCommentary": string}, '
                '"prioritizedActions": [string], "additionalDataLimitations": [string]}.'
            )

            user_input = (
                "<UNTRUSTED_METRICS>"
                + _sanitize_text(
                    json.dumps(
                        {
                            "filters": payload.filters,
                            "keyMetrics": km,
                            "shipmentStats": payload.shipmentStats,
                            "costStats": payload.costStats,
                            "documentationStats": payload.documentationStats,
                            "complianceStats": payload.complianceStats,
                            "productMarketStats": payload.productMarketStats,
                            "operationalStats": payload.operationalStats,
                            "anomalies": payload.anomalies,
                            "dataLimitations": limitations,
                        },
                        default=str,
                    )
                )
                + "</UNTRUSTED_METRICS>"
            )

            parsed_raw, res = await client.create_json_response(
                instructions=sys_prompt,
                user_input=user_input,
                temperature=0.1,
            )
            validated = LLMInsightsResponseSchema.model_validate(parsed_raw)
            provider_used = res.provider or "openai"
            model_used = res.model
            usage_metrics = _build_usage(res, settings, provider_used)

            if validated.executiveSummary.strip():
                executive_summary = validated.executiveSummary.strip()
            c = validated.categoryCommentaries
            if c.shipmentCommentary.strip():
                ship_commentary = c.shipmentCommentary.strip()
            if c.costCommentary.strip():
                cost_commentary = c.costCommentary.strip()
            if c.documentationCommentary.strip():
                doc_commentary = c.documentationCommentary.strip()
            if c.complianceCommentary.strip():
                cmp_commentary = c.complianceCommentary.strip()
            if c.productCommentary.strip():
                prod_commentary = c.productCommentary.strip()
            if c.operationalCommentary.strip():
                ops_commentary = c.operationalCommentary.strip()

            for act in validated.prioritizedActions:
                if act.strip() and act.strip() not in actions:
                    actions.append(act.strip())
            for lim in validated.additionalDataLimitations:
                if lim.strip() and lim.strip() not in limitations:
                    limitations.append(lim.strip())
        except Exception as exc:
            provider_used = "deterministic_fallback"
            fallback_used = True
            fallback_reason = (
                classify_openai_error(exc)[2] if isinstance(exc, AIServiceError) else "openai_schema_or_runtime_error"
            )
            usage_metrics = _build_usage(None, settings, provider_used)
    elif total_records > 0:
        fallback_used = True
        fallback_reason = "openai_not_configured"
    else:
        provider_used = "deterministic_analytics"
        fallback_used = False

    confidence = round(min(0.92, 0.35 + min(0.57, total_records * 0.03)), 2) if total_records > 0 else 0.0

    return {
        "success": True,
        "executiveSummary": executive_summary,
        "keyMetrics": km,
        "shipmentInsights": {
            "metrics": payload.shipmentStats,
            "aiInterpretation": ship_commentary,
        },
        "costInsights": {
            "metrics": payload.costStats,
            "aiInterpretation": cost_commentary,
        },
        "documentationInsights": {
            "metrics": payload.documentationStats,
            "aiInterpretation": doc_commentary,
        },
        "complianceInsights": {
            "metrics": payload.complianceStats,
            "aiInterpretation": cmp_commentary,
        },
        "productInsights": {
            "metrics": payload.productMarketStats,
            "aiInterpretation": prod_commentary,
        },
        "operationalInsights": {
            "metrics": payload.operationalStats,
            "aiInterpretation": ops_commentary,
        },
        "anomalies": payload.anomalies,
        "recommendedActions": actions,
        "dataLimitations": limitations,
        "confidence": confidence,
        "provider": provider_used,
        "model": model_used,
        "usage": usage_metrics,
        "fallbackUsed": fallback_used,
        **({"fallbackReason": fallback_reason} if fallback_reason else {}),
    }
