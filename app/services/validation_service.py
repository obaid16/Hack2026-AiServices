from decimal import Decimal, InvalidOperation
import re
from app.schemas.extraction import (
    DOCUMENT_TYPE_REQUIRED_FIELDS,
    ExtractedFieldRecord,
    SupportedDocumentType,
)
from app.schemas.processing import OCRResult
from app.utils.text import evidence_matches_page

STANDARD_INCOTERMS = {
    "EXW", "FCA", "CPT", "CIP", "DAP", "DPU", "DDP", "FAS", "FOB", "CFR", "CIF"
}
LOW_CONFIDENCE_THRESHOLD = 0.75


def _to_decimal(val) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        cleaned = re.sub(r"[,$\s]", "", str(val))
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def validate_extraction_deterministically(
    detected_type: SupportedDocumentType,
    fields: list[ExtractedFieldRecord],
    ocr_result: OCRResult,
) -> dict:
    """
    Deterministic post-AI validation:
    - Verifies evidence text appears on the cited OCR page (anti-hallucination safeguard)
    - Detects missing required fields per document type
    - Flags low-confidence fields (< 0.75)
    - Detects ambiguous dates and non-standard Incoterms
    - Verifies line-item and grand-total arithmetic with Decimal
    """
    page_map = {p.pageNumber: p.text for p in ocr_result.pages}
    present_keys: set[str] = set()
    missing_fields: list[dict] = []
    ambiguous_fields: list[dict] = []
    low_confidence_fields: list[dict] = []
    warnings: list[str] = []
    validation_errors: list[dict] = []

    line_items_by_idx: dict[int, dict[str, Decimal]] = {}

    for field in fields:
        has_value = field.value is not None and str(field.value).strip() != ""
        if has_value:
            present_keys.add(field.fieldKey)
            if field.lineItemIndex is not None:
                present_keys.add("lineItems")

            # Verify evidence text against cited OCR page
            if field.source.page and field.source.evidenceText:
                page_text = page_map.get(field.source.page, "")
                if not evidence_matches_page(field.source.evidenceText, page_text):
                    field.confidence = min(field.confidence, 0.55)
                    ambiguous_fields.append(
                        {
                            "fieldKey": field.fieldKey,
                            "fieldLabel": field.fieldLabel,
                            "reason": f"Cited evidenceText was not verified verbatim on page {field.source.page}",
                        }
                    )
                    warnings.append(
                        f"Evidence mismatch for '{field.fieldKey}' on page {field.source.page}; confidence capped for human review."
                    )
            elif not field.source.evidenceText:
                field.confidence = min(field.confidence, 0.6)
                warnings.append(f"Field '{field.fieldKey}' lacks source evidence text.")

            if field.confidence < LOW_CONFIDENCE_THRESHOLD:
                low_confidence_fields.append(
                    {
                        "fieldKey": field.fieldKey,
                        "fieldLabel": field.fieldLabel,
                        "confidence": field.confidence,
                        "page": field.source.page,
                    }
                )

            # Ambiguous Incoterm check
            if field.fieldKey in ("incoterm", "requestedIncoterm"):
                code = str(field.value).strip().upper()
                if code not in STANDARD_INCOTERMS:
                    ambiguous_fields.append(
                        {
                            "fieldKey": field.fieldKey,
                            "fieldLabel": field.fieldLabel,
                            "reason": f"Unrecognized or ambiguous Incoterm '{field.value}'",
                        }
                    )

            # Ambiguous date check
            if field.fieldKey in (
                "poDate", "invoiceDate", "deliveryDate", "packingListDate",
                "proformaDate", "validityDate",
            ):
                val_str = str(field.value).strip()
                if len(val_str) < 6 or not re.search(r"\d", val_str):
                    ambiguous_fields.append(
                        {
                            "fieldKey": field.fieldKey,
                            "fieldLabel": field.fieldLabel,
                            "reason": f"Ambiguous date value '{val_str}'",
                        }
                    )

            # Collect numeric line-item fields for deterministic arithmetic check
            if field.lineItemIndex is not None:
                bucket = line_items_by_idx.setdefault(field.lineItemIndex, {})
                for metric in ("quantity", "unitPrice", "lineTotal"):
                    if field.fieldKey.endswith(metric):
                        dec = _to_decimal(field.value)
                        if dec is not None:
                            bucket[metric] = dec

    # Required fields check
    required_defs = DOCUMENT_TYPE_REQUIRED_FIELDS.get(detected_type, [])
    for req_key, req_label in required_defs:
        if req_key not in present_keys:
            missing_fields.append(
                {
                    "fieldKey": req_key,
                    "fieldLabel": req_label,
                    "severity": "WARNING",
                    "reason": f"Required field '{req_label}' was not found in extracted output",
                }
            )

    # Line item arithmetic check
    sum_line_totals = Decimal("0")
    has_line_totals = False
    for idx, metrics in sorted(line_items_by_idx.items()):
        qty = metrics.get("quantity")
        price = metrics.get("unitPrice")
        total = metrics.get("lineTotal")
        if total is not None:
            has_line_totals = True
            sum_line_totals += total
        if qty is not None and price is not None and total is not None:
            expected = (qty * price).quantize(Decimal("0.01"))
            if abs(expected - total.quantize(Decimal("0.01"))) > Decimal("0.05"):
                validation_errors.append(
                    {
                        "fieldKey": f"lineItems[{idx}].lineTotal",
                        "fieldLabel": f"Line Item {idx + 1} Total",
                        "severity": "ERROR",
                        "reason": f"Arithmetic conflict: quantity ({qty}) * unitPrice ({price}) = {expected}, extracted lineTotal = {total}",
                    }
                )

    # Check grandTotal / totalAmount vs sum of line totals when no discounts/charges/taxes present
    total_fields = [
        f for f in fields if f.fieldKey in ("totalAmount", "grandTotal") and f.value is not None
    ]
    has_adjustments = any(
        f.fieldKey in ("discounts", "charges", "taxes") and f.value not in (None, 0, "0")
        for f in fields
    )
    if has_line_totals and total_fields and not has_adjustments:
        doc_total = _to_decimal(total_fields[0].value)
        if doc_total is not None:
            if abs(sum_line_totals.quantize(Decimal("0.01")) - doc_total.quantize(Decimal("0.01"))) > Decimal("0.10"):
                validation_errors.append(
                    {
                        "fieldKey": total_fields[0].fieldKey,
                        "fieldLabel": total_fields[0].fieldLabel,
                        "severity": "WARNING",
                        "reason": f"Sum of line totals ({sum_line_totals}) differs from extracted {total_fields[0].fieldKey} ({doc_total})",
                    }
                )

    confidences = [f.confidence for f in fields if f.value is not None]
    confidence_summary = {
        "totalFields": len(fields),
        "nonNullFields": len(confidences),
        "average": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "min": round(min(confidences), 4) if confidences else 0.0,
        "lowConfidenceCount": len(low_confidence_fields),
    }

    return {
        "confidenceSummary": confidence_summary,
        "missingFields": missing_fields,
        "ambiguousFields": ambiguous_fields,
        "lowConfidenceFields": low_confidence_fields,
        "warnings": warnings,
        "validationErrors": validation_errors,
    }
