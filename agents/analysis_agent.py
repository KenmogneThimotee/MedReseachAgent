import json
import logging
from state import ResearchState
from utils.llm_client import get_analysis_client

logger = logging.getLogger(__name__)


def analysis_node(state: ResearchState) -> ResearchState:
    state["current_step"] = "analysis"

    pico_data = state.get("extraction_results", [])
    query = state.get("query", "")

    if not pico_data:
        logger.warning("No extraction results to analyze")
        state["analysis_results"] = _empty_analysis()
        return state

    client = get_analysis_client()

    system_prompt = (
        "You are an expert medical researcher performing a meta-analysis. "
        "Given PICO extractions from multiple studies, identify patterns, "
        "contradictions, and research gaps. Be specific and cite study data."
    )

    user_prompt = (
        f"Research question: {query}\n\n"
        f"PICO data from {len(pico_data)} studies:\n"
        f"{json.dumps(pico_data, indent=2)}\n\n"
        "Analyze and return JSON with these keys:\n"
        '- "themes": list of common themes/patterns found across studies\n'
        '- "contradictions": list of conflicting findings between studies\n'
        '- "research_gaps": list of gaps or limitations in the evidence\n'
        '- "synthesis": a narrative synthesis paragraph summarizing the evidence\n\n'
        "Return ONLY valid JSON."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        result = client.chat_json(messages)

        for key in ["themes", "contradictions", "research_gaps", "synthesis"]:
            if key not in result:
                result[key] = [] if key != "synthesis" else ""

        state["analysis_results"] = result
        logger.info(
            "Analysis complete: %d themes, %d contradictions",
            len(result.get("themes", [])),
            len(result.get("contradictions", [])),
        )
    except Exception as e:
        logger.error("Analysis failed: %s", e)
        state["analysis_results"] = _empty_analysis()

    return state


def _empty_analysis() -> dict:
    return {
        "themes": [],
        "contradictions": [],
        "research_gaps": [],
        "synthesis": "",
    }
