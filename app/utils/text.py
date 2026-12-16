import re


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def evidence_matches_page(evidence_text: str | None, page_text: str) -> bool:
    """
    Deterministically checks whether cited evidence text appears (ignoring whitespace differences)
    inside the OCR text for the cited page.
    """
    if not evidence_text or not page_text:
        return False
    norm_evidence = normalize_whitespace(evidence_text).lower()
    norm_page = normalize_whitespace(page_text).lower()
    if len(norm_evidence) < 2:
        return False
    return norm_evidence in norm_page
