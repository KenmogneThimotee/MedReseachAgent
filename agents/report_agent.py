import json
import logging
from state import ResearchState
from utils.llm_client import get_text_client

logger = logging.getLogger(__name__)


def report_node(state: ResearchState) -> ResearchState:
    state["current_step"] = "report_generation"

    query = state.get("query", "")
    research_plan = state.get("research_plan", "")
    extraction_results = state.get("extraction_results", [])
    analysis_results = state.get("analysis_results", {})
    vision_analysis = state.get("vision_analysis", [])

    client = get_text_client()

    pico_table = _format_pico_table(extraction_results)
    vision_section = _format_vision_section(vision_analysis)

    system_prompt = (
        "You are a medical writer producing a systematic review report. "
        "Write a comprehensive, well-structured report in Markdown format. "
        "Be precise, cite specific data from the studies, and maintain academic tone."
    )

    user_prompt = (
        f'Generate a systematic review report for the research question: "{query}"\n\n'
        f"Research plan:\n{research_plan}\n\n"
        f"Study data (PICO extractions):\n{pico_table}\n\n"
        f"Meta-analysis results:\n"
        f"Themes: {json.dumps(analysis_results.get('themes', []))}\n"
        f"Contradictions: {json.dumps(analysis_results.get('contradictions', []))}\n"
        f"Research gaps: {json.dumps(analysis_results.get('research_gaps', []))}\n"
        f"Synthesis: {analysis_results.get('synthesis', '')}\n\n"
    )

    if vision_section:
        user_prompt += f"Visual evidence from charts/figures:\n{vision_section}\n\n"

    user_prompt += (
        "Generate the report with these Markdown sections:\n"
        "## Abstract\n(A brief summary of the review)\n\n"
        "## Methods\n(Describe the approach, number of studies, extraction method)\n\n"
        "## Included Studies\n(Summarize each study's PICO data)\n\n"
        "## Results\n(Thematic analysis, key findings, effect sizes where available)\n\n"
        "## Discussion\n(Interpret findings, note contradictions, clinical implications)\n\n"
        "## Limitations\n(Research gaps, study limitations)\n\n"
        "## Conclusion\n(Summary of evidence, recommendations)\n\n"
        "Write the full report now."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        report = client.chat(messages, max_tokens=4096)
        state["final_report"] = report
        logger.info("Report generated (%d chars)", len(report))
    except Exception as e:
        logger.error("Report generation failed: %s", e)
        state["final_report"] = f"## Report Generation Failed\n\nError: {e}"

    return state


def _format_pico_table(extraction_results: list) -> str:
    if not extraction_results:
        return "No studies extracted."

    lines = [
        "| Study | Population | Intervention | Comparison | Outcome |",
        "|-------|-----------|--------------|------------|---------|",
    ]

    for r in extraction_results:
        pid = r.get("source_paper_id", "N/A")
        pop = r.get("population", "N/A")[:60]
        intv = r.get("intervention", "N/A")[:60]
        comp = r.get("comparison", "N/A")[:60]
        out = r.get("outcome", "N/A")[:60]
        lines.append(f"| {pid} | {pop} | {intv} | {comp} | {out} |")

    return "\n".join(lines)


def _format_vision_section(vision_analysis: list) -> str:
    if not vision_analysis:
        return ""

    lines = []
    for v in vision_analysis:
        path = v.get("image_path", "unknown")
        desc = v.get("description", "No description")
        findings = v.get("key_findings", [])
        lines.append(f"- **{path}**: {desc}")
        if findings:
            for f in findings:
                lines.append(f"  - {f}")

    return "\n".join(lines)
