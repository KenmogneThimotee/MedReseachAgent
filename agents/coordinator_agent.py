import logging
from state import ResearchState
from utils.llm_client import get_text_client

logger = logging.getLogger(__name__)


def coordinator_node(state: ResearchState) -> ResearchState:
    state["current_step"] = "coordinator_planning"
    state["extraction_results"] = []
    state["analysis_results"] = {}
    state["vision_analysis"] = []
    state["qa_score"] = 0.0
    state["qa_checks"] = []
    state["final_report"] = ""
    state["research_plan"] = ""

    query = state.get("query", "")
    paper_count = len(state.get("papers", []))

    client = get_text_client()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a research coordinator for systematic medical literature reviews. "
                "Given a research question and the number of papers to analyze, generate a "
                "structured research plan."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Research question: {query}\n"
                f"Number of papers to analyze: {paper_count}\n\n"
                "Generate a research plan with:\n"
                "1. Key search terms and concepts\n"
                "2. Inclusion/exclusion criteria for data extraction\n"
                "3. Priority data elements to extract\n"
                "4. Analysis approach\n\n"
                "Return your plan as plain text (not JSON). Be concise."
            ),
        },
    ]

    try:
        plan = client.chat(messages)
        state["research_plan"] = plan
        logger.info("Coordinator generated research plan (%d chars)", len(plan))
    except Exception as e:
        logger.error("Coordinator failed: %s", e)
        state["research_plan"] = (
            f"Research plan for: {query}. Analyze {paper_count} papers using PICO framework."
        )

    return state
