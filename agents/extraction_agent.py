import json
import logging
from state import ResearchState
from utils.llm_client import get_text_client

logger = logging.getLogger(__name__)


def extraction_node(state: ResearchState) -> ResearchState:
    state["current_step"] = "extraction"

    client = get_text_client()
    extraction_results = []

    system_prompt = (
        "You are a medical research data extractor. Extract PICO data from research papers. "
        "PICO stands for:\n"
        "- Population: Who was studied (demographics, condition, sample size)\n"
        "- Intervention: What treatment/action was applied (drug, dosage, duration)\n"
        "- Comparison: What was the control/comparator (placebo, standard care, another drug)\n"
        "- Outcome: What was measured and the result (effect size, p-values, clinical significance)\n\n"
        "Return ONLY valid JSON with keys: population, intervention, comparison, outcome. "
        "Use empty strings for elements not found in the text."
    )

    for i, paper in enumerate(state.get("papers", [])):
        paper_id = paper.get("id", f"paper_{i}")
        paper_text = paper.get("text", "")

        if not paper_text.strip():
            logger.warning("Paper %s has no text, skipping", paper_id)
            extraction_results.append(_empty_result(paper_id))
            continue

        user_prompt = (
            f"Extract PICO data from this research paper:\n\n"
            f"---\n{paper_text[:4000]}\n---\n\n"
            f"Paper ID: {paper_id}\n\n"
            "Return JSON with keys: population, intervention, comparison, outcome"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            result = client.chat_json(messages)
            result["source_paper_id"] = paper_id
            extraction_results.append(result)
            logger.info("Extracted PICO for paper %s", paper_id)
        except Exception as e:
            logger.error("Extraction failed for paper %s: %s", paper_id, e)
            extraction_results.append(_empty_result(paper_id))

    state["extraction_results"] = extraction_results
    return state


def _empty_result(paper_id: str) -> dict:
    return {
        "population": "",
        "intervention": "",
        "comparison": "",
        "outcome": "",
        "source_paper_id": paper_id,
    }
