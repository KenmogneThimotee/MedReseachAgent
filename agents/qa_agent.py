import json
import logging
from state import ResearchState
from utils.llm_client import get_text_client

logger = logging.getLogger(__name__)


def qa_node(state: ResearchState) -> ResearchState:
    state["current_step"] = "quality_assurance"

    report = state.get("final_report", "")
    extraction_results = state.get("extraction_results", [])
    analysis_results = state.get("analysis_results", {})
    query = state.get("query", "")

    client = get_text_client()

    system_prompt = (
        "You are a quality assurance reviewer for medical systematic reviews. "
        "Evaluate the report for completeness, consistency, and evidence quality."
    )

    user_prompt = (
        f"Research question: {query}\n\n"
        f"Number of studies extracted: {len(extraction_results)}\n"
        f"Number of themes identified: {len(analysis_results.get('themes', []))}\n"
        f"Number of contradictions found: {len(analysis_results.get('contradictions', []))}\n"
        f"Number of research gaps: {len(analysis_results.get('research_gaps', []))}\n\n"
        f"Generated report:\n{report[:6000]}\n\n"
        "Evaluate this systematic review and return JSON with:\n"
        '- "score": a float from 0.0 to 1.0 (1.0 = excellent)\n'
        '- "issues": list of problems found\n'
        '- "strengths": list of positive aspects\n\n'
        "Scoring criteria:\n"
        "- Are all PICO elements covered? (0.2)\n"
        "- Is the analysis consistent with the data? (0.3)\n"
        "- Are conclusions supported by evidence? (0.3)\n"
        "- Is the report well-structured and complete? (0.2)\n\n"
        "Return ONLY valid JSON."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        result = client.chat_json(messages)
        score = result.get("score", 0.5)
        score = max(0.0, min(1.0, float(score)))
        issues = result.get("issues", [])
        strengths = result.get("strengths", [])

        state["qa_score"] = score
        state["qa_checks"] = issues + [f"Strength: {s}" for s in strengths]
        logger.info(
            "QA score: %.2f, issues: %d, strengths: %d",
            score,
            len(issues),
            len(strengths),
        )
    except Exception as e:
        logger.error("QA evaluation failed: %s", e)
        state["qa_score"] = _basic_qa_score(state)
        state["qa_checks"] = [f"LLM-based QA failed: {e}"]

    return state


def _basic_qa_score(state: ResearchState) -> float:
    score = 0.0

    if state.get("extraction_results"):
        score += 0.2

    if state.get("analysis_results", {}).get("synthesis"):
        score += 0.2

    if state.get("final_report"):
        score += 0.3

    if len(state.get("extraction_results", [])) > 0:
        non_empty = sum(
            1
            for r in state["extraction_results"]
            if r.get("population") or r.get("intervention")
        )
        if non_empty > 0:
            score += 0.3

    return score
