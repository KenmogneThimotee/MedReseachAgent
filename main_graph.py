import logging
from typing import Dict, List

from state import ResearchState
from agents.coordinator_agent import coordinator_node
from agents.extraction_agent import extraction_node
from agents.analysis_agent import analysis_node
from agents.vision_agent import vision_node
from agents.report_agent import report_node
from agents.qa_agent import qa_node
from config import config

logger = logging.getLogger(__name__)

try:
    from langgraph.graph import StateGraph, END

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False


def run_sequential_pipeline(state: ResearchState) -> ResearchState:
    state = coordinator_node(state)
    state = extraction_node(state)
    state = analysis_node(state)
    state = vision_node(state)
    state = report_node(state)
    state = qa_node(state)
    return state


class MedResearchSystem:
    def __init__(self, use_langgraph: bool = None):
        self.use_langgraph = (
            use_langgraph if use_langgraph is not None else True
        ) and LANGGRAPH_AVAILABLE

        if self.use_langgraph:
            self.graph = self._build_langgraph()
            logger.info("Using LangGraph orchestration")
        else:
            logger.info("Using sequential pipeline")

    def _build_langgraph(self):
        workflow = StateGraph(ResearchState)

        workflow.add_node("coordinator", coordinator_node)
        workflow.add_node("extraction", extraction_node)
        workflow.add_node("analysis", analysis_node)
        workflow.add_node("vision", vision_node)
        workflow.add_node("report", report_node)
        workflow.add_node("qa", qa_node)

        workflow.set_entry_point("coordinator")

        workflow.add_edge("coordinator", "extraction")
        workflow.add_edge("extraction", "analysis")
        workflow.add_edge("analysis", "vision")
        workflow.add_edge("vision", "report")
        workflow.add_edge("report", "qa")
        workflow.add_edge("qa", END)

        return workflow.compile()

    def process_research_query(
        self,
        query: str,
        papers: List[Dict],
        step_callback=None,
    ) -> ResearchState:
        state: ResearchState = {
            "query": query,
            "papers": papers,
            "research_plan": "",
            "extraction_results": [],
            "analysis_results": {},
            "vision_analysis": [],
            "final_report": "",
            "qa_score": 0.0,
            "qa_checks": [],
            "current_step": "",
        }

        if self.use_langgraph:
            result = self.graph.invoke(state)
        else:
            result = run_sequential_pipeline(state)

        return result

    def process_research_query_streaming(
        self,
        query: str,
        papers: List[Dict],
    ):
        state: ResearchState = {
            "query": query,
            "papers": papers,
            "research_plan": "",
            "extraction_results": [],
            "analysis_results": {},
            "vision_analysis": [],
            "final_report": "",
            "qa_score": 0.0,
            "qa_checks": [],
            "current_step": "",
        }

        steps = [
            ("coordinator", coordinator_node, "Planning research strategy..."),
            ("extraction", extraction_node, "Extracting PICO data from papers..."),
            ("analysis", analysis_node, "Performing meta-analysis..."),
            ("vision", vision_node, "Analyzing charts and figures..."),
            ("report", report_node, "Generating systematic review report..."),
            ("qa", qa_node, "Running quality assurance..."),
        ]

        for step_name, step_fn, step_desc in steps:
            logger.info("Step: %s", step_name)
            state = step_fn(state)
            yield step_name, step_desc, state


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    system = MedResearchSystem()

    test_papers = [
        {
            "id": "paper_0",
            "text": (
                "Patient Population: 200 women aged 18-45 with PCOS. "
                "Intervention: Metformin 1500mg daily for 12 weeks. "
                "Comparison: Placebo group of 100 women. "
                "Outcome: Improved ovulation rates (OR 2.3, 95% CI 1.5-3.5, p<0.001)."
            ),
            "images": [],
        },
        {
            "id": "paper_1",
            "text": (
                "Patient Population: 150 patients with type 2 diabetes, aged 30-65. "
                "Intervention: Metformin 1000mg twice daily for 24 weeks. "
                "Comparison: Standard care with diet and exercise. "
                "Outcome: Reduced HbA1c levels by 1.2% (p<0.01)."
            ),
            "images": [],
        },
    ]

    for step_name, step_desc, state in system.process_research_query_streaming(
        "efficacy of metformin for PCOS and diabetes", test_papers
    ):
        print(f"\n[{step_name}] {step_desc}")

    print(f"\nFinal QA Score: {state['qa_score']:.2f}")
    print(f"Extraction results: {len(state['extraction_results'])}")
    print(f"Report length: {len(state['final_report'])} chars")
