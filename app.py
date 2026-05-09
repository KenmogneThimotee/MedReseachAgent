import os
import logging
import gradio as gr
from main_graph import MedResearchSystem
from utils.pdf_extractor import extract_text_from_pdf, extract_images_from_pdf
from config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

system = MedResearchSystem()


def process_papers(query, paper_files, progress=gr.Progress()):
    if not query or not query.strip():
        raise gr.Error("Please enter a research query.")

    if not paper_files or len(paper_files) == 0:
        raise gr.Error("Please upload at least one PDF file.")

    progress(0, desc="Reading PDF files...")

    papers = []
    all_image_paths = []

    for i, file in enumerate(paper_files):
        file_path = file.name if hasattr(file, "name") else str(file)
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            try:
                text = extract_text_from_pdf(file_path)
                images = extract_images_from_pdf(
                    file_path, output_dir=f"/tmp/medresearch_images/{i}"
                )
                all_image_paths.extend(images)
                papers.append({"id": f"paper_{i}", "text": text, "images": images})
            except Exception as e:
                logger.error("Failed to process PDF %s: %s", file_path, e)
                raise gr.Error(
                    f"Failed to process PDF: {os.path.basename(file_path)} — {e}"
                )
        else:
            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                papers.append({"id": f"paper_{i}", "text": text, "images": []})
            except Exception as e:
                logger.error("Failed to read file %s: %s", file_path, e)
                raise gr.Error(
                    f"Failed to read file: {os.path.basename(file_path)} — {e}"
                )

    if not any(p.get("text", "").strip() for p in papers):
        raise gr.Error("No text could be extracted from the uploaded files.")

    final_state = None

    step_progress = {
        "coordinator": (0.1, 0.2),
        "extraction": (0.2, 0.4),
        "analysis": (0.4, 0.6),
        "vision": (0.6, 0.75),
        "report": (0.75, 0.9),
        "qa": (0.9, 1.0),
    }

    for step_name, step_desc, state in system.process_research_query_streaming(
        query, papers
    ):
        progress_range = step_progress.get(step_name, (0.5, 0.6))
        progress(progress_range[1], desc=step_desc)
        final_state = state

    if final_state is None:
        raise gr.Error("Pipeline produced no results.")

    report_md = final_state.get("final_report", "No report generated.")
    pico_df = _build_pico_dataframe(final_state.get("extraction_results", []))
    analysis_md = _build_analysis_section(final_state.get("analysis_results", {}))
    vision_gallery = _build_vision_gallery(final_state.get("vision_analysis", []))
    qa_score = final_state.get("qa_score", 0.0)
    qa_checks = _build_qa_section(final_state.get("qa_checks", []))

    return report_md, pico_df, analysis_md, vision_gallery, qa_score, qa_checks


def _build_pico_dataframe(extraction_results):
    if not extraction_results:
        return []

    rows = []
    for r in extraction_results:
        rows.append(
            [
                r.get("source_paper_id", ""),
                r.get("population", ""),
                r.get("intervention", ""),
                r.get("comparison", ""),
                r.get("outcome", ""),
            ]
        )
    return rows


def _build_analysis_section(analysis_results):
    if not analysis_results:
        return "No analysis results available."

    md = ""

    themes = analysis_results.get("themes", [])
    if themes:
        md += "### Themes\n"
        for t in themes:
            md += f"- {t}\n"
        md += "\n"

    contradictions = analysis_results.get("contradictions", [])
    if contradictions:
        md += "### Contradictions\n"
        for c in contradictions:
            md += f"- {c}\n"
        md += "\n"

    gaps = analysis_results.get("research_gaps", [])
    if gaps:
        md += "### Research Gaps\n"
        for g in gaps:
            md += f"- {g}\n"
        md += "\n"

    synthesis = analysis_results.get("synthesis", "")
    if synthesis:
        md += f"### Synthesis\n{synthesis}\n"

    return md or "No analysis details available."


def _build_vision_gallery(vision_analysis):
    if not vision_analysis:
        return [], "No images were found in the uploaded papers."

    images = []
    descriptions = ""

    for v in vision_analysis:
        path = v.get("image_path", "")
        desc = v.get("description", "No description available.")
        findings = v.get("key_findings", [])

        if path and os.path.exists(path):
            images.append(path)

        descriptions += f"**{os.path.basename(path)}**\n\n{desc}\n\n"
        if findings:
            for f in findings:
                descriptions += f"- {f}\n"
            descriptions += "\n"

    return images, descriptions or "No vision analysis available."


def _build_qa_section(qa_checks):
    if not qa_checks:
        return "No QA checks available."

    md = "### QA Evaluation\n"
    for check in qa_checks:
        if check.startswith("Strength:"):
            md += f"✅ {check}\n"
        else:
            md += f"⚠️ {check}\n"
    return md


with gr.Blocks(
    title="MedResearchAgent — AI Systematic Review Assistant",
    theme=gr.themes.Soft(),
) as app:
    gr.Markdown(
        "# MedResearchAgent\n"
        "Upload medical research papers and get a comprehensive systematic review powered by AI agents."
    )

    with gr.Row():
        query_input = gr.Textbox(
            label="Research Query",
            placeholder="e.g., Efficacy of metformin for PCOS in reproductive-age women",
            lines=2,
            scale=3,
        )
        file_input = gr.File(
            label="Research Papers (PDF)",
            file_count="multiple",
            file_types=[".pdf", ".txt"],
            scale=2,
        )

    analyze_btn = gr.Button("Analyze Papers", variant="primary", size="lg")

    with gr.Tabs():
        with gr.Tab("Report"):
            report_output = gr.Markdown(label="Systematic Review Report")

        with gr.Tab("PICO Extraction"):
            pico_table = gr.Dataframe(
                headers=[
                    "Study",
                    "Population",
                    "Intervention",
                    "Comparison",
                    "Outcome",
                ],
                label="Extracted PICO Data",
                wrap=True,
            )

        with gr.Tab("Analysis"):
            analysis_output = gr.Markdown(label="Meta-Analysis Results")

        with gr.Tab("Visual Evidence"):
            with gr.Row():
                vision_gallery = gr.Gallery(
                    label="Extracted Charts & Figures",
                    columns=3,
                    height="auto",
                )
            vision_descriptions = gr.Markdown(label="Chart Descriptions")

        with gr.Tab("Quality Assurance"):
            with gr.Row():
                qa_score_output = gr.Number(
                    label="Quality Score",
                    precision=2,
                    minimum=0,
                    maximum=1,
                )
            qa_checks_output = gr.Markdown(label="QA Details")

    analyze_btn.click(
        fn=process_papers,
        inputs=[query_input, file_input],
        outputs=[
            report_output,
            pico_table,
            analysis_output,
            vision_gallery,
            qa_score_output,
            qa_checks_output,
        ],
    )


if __name__ == "__main__":
    app.launch(server_name=config.HOST, server_port=config.PORT)
