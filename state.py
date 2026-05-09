from typing import TypedDict, List, Dict


class ResearchState(TypedDict):
    query: str
    papers: List[Dict]
    research_plan: str
    extraction_results: List[Dict]
    analysis_results: Dict
    vision_analysis: List[Dict]
    final_report: str
    qa_score: float
    qa_checks: List[str]
    current_step: str
