import json
import pytest
from unittest.mock import patch, MagicMock
from state import ResearchState
from agents.coordinator_agent import coordinator_node
from agents.extraction_agent import extraction_node
from agents.analysis_agent import analysis_node
from agents.vision_agent import vision_node
from agents.report_agent import report_node
from agents.qa_agent import qa_node


def _make_state(**overrides) -> ResearchState:
    base = {
        "query": "efficacy of metformin for PCOS",
        "papers": [],
        "research_plan": "",
        "extraction_results": [],
        "analysis_results": {},
        "vision_analysis": [],
        "final_report": "",
        "qa_score": 0.0,
        "qa_checks": [],
        "current_step": "",
    }
    base.update(overrides)
    return base


MOCK_PLAN = (
    "1. Search terms: metformin, PCOS\n2. Include RCTs only\n3. Extract PICO data"
)


class TestCoordinatorAgent:
    @patch("agents.coordinator_agent.get_text_client")
    def test_generates_research_plan(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.return_value = MOCK_PLAN
        mock_get_client.return_value = mock_client

        state = _make_state()
        result = coordinator_node(state)

        assert result["current_step"] == "coordinator_planning"
        assert result["research_plan"] == MOCK_PLAN
        assert result["extraction_results"] == []

    @patch("agents.coordinator_agent.get_text_client")
    def test_fallback_on_failure(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.side_effect = Exception("Connection refused")
        mock_get_client.return_value = mock_client

        state = _make_state()
        result = coordinator_node(state)

        assert "metformin" in result["research_plan"]


class TestExtractionAgent:
    @patch("agents.extraction_agent.get_text_client")
    def test_extracts_pico_from_paper(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat_json.return_value = {
            "population": "200 women with PCOS",
            "intervention": "Metformin 1500mg",
            "comparison": "Placebo",
            "outcome": "Improved ovulation",
        }
        mock_get_client.return_value = mock_client

        state = _make_state(
            papers=[
                {
                    "id": "paper_0",
                    "text": "Population: 200 women with PCOS. Intervention: Metformin.",
                    "images": [],
                }
            ]
        )
        result = extraction_node(state)

        assert result["current_step"] == "extraction"
        assert len(result["extraction_results"]) == 1
        assert result["extraction_results"][0]["population"] == "200 women with PCOS"
        assert result["extraction_results"][0]["source_paper_id"] == "paper_0"

    @patch("agents.extraction_agent.get_text_client")
    def test_handles_empty_paper(self, mock_get_client):
        mock_get_client.return_value = MagicMock()

        state = _make_state(papers=[{"id": "empty", "text": "", "images": []}])
        result = extraction_node(state)

        assert len(result["extraction_results"]) == 1
        assert result["extraction_results"][0]["source_paper_id"] == "empty"

    @patch("agents.extraction_agent.get_text_client")
    def test_handles_llm_failure(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat_json.side_effect = Exception("LLM error")
        mock_get_client.return_value = mock_client

        state = _make_state(papers=[{"id": "p1", "text": "Some text", "images": []}])
        result = extraction_node(state)

        assert len(result["extraction_results"]) == 1
        assert result["extraction_results"][0]["source_paper_id"] == "p1"


class TestAnalysisAgent:
    @patch("agents.analysis_agent.get_analysis_client")
    def test_performs_meta_analysis(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat_json.return_value = {
            "themes": ["Metformin improves ovulation"],
            "contradictions": ["Different dosages"],
            "research_gaps": ["Limited long-term data"],
            "synthesis": "Metformin shows promise for PCOS.",
        }
        mock_get_client.return_value = mock_client

        state = _make_state(
            extraction_results=[
                {
                    "population": "PCOS",
                    "intervention": "Metformin",
                    "comparison": "Placebo",
                    "outcome": "Improved",
                },
            ]
        )
        result = analysis_node(state)

        assert result["current_step"] == "analysis"
        assert "themes" in result["analysis_results"]
        assert len(result["analysis_results"]["themes"]) == 1

    @patch("agents.analysis_agent.get_analysis_client")
    def test_handles_empty_data(self, mock_get_client):
        mock_get_client.return_value = MagicMock()

        state = _make_state(extraction_results=[])
        result = analysis_node(state)

        assert result["analysis_results"]["synthesis"] == ""


class TestVisionAgent:
    @patch("agents.vision_agent.LLMClient")
    def test_analyzes_images(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.vision_chat.return_value = "A bar chart showing treatment effects."
        mock_client_cls.return_value = mock_client

        state = _make_state(
            papers=[
                {
                    "id": "paper_0",
                    "text": "some text",
                    "images": ["/tmp/test_chart.png"],
                }
            ]
        )

        with patch(
            "agents.vision_agent._encode_image",
            return_value="data:image/png;base64,abc",
        ):
            result = vision_node(state)

        assert result["current_step"] == "vision_analysis"
        assert len(result["vision_analysis"]) == 1
        assert "bar chart" in result["vision_analysis"][0]["description"]

    def test_skips_papers_without_images(self):
        state = _make_state(papers=[{"id": "p0", "text": "text", "images": []}])
        result = vision_node(state)

        assert result["vision_analysis"] == []


class TestReportAgent:
    @patch("agents.report_agent.get_text_client")
    def test_generates_report(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.return_value = "## Abstract\nThis is a systematic review."
        mock_get_client.return_value = mock_client

        state = _make_state(
            research_plan="Plan",
            extraction_results=[{"population": "PCOS", "intervention": "Metformin"}],
            analysis_results={
                "themes": ["t1"],
                "contradictions": [],
                "research_gaps": [],
                "synthesis": "Good",
            },
            vision_analysis=[],
        )
        result = report_node(state)

        assert result["current_step"] == "report_generation"
        assert "systematic review" in result["final_report"]


class TestQAAgent:
    @patch("agents.qa_agent.get_text_client")
    def test_scores_report(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat_json.return_value = {
            "score": 0.85,
            "issues": [],
            "strengths": ["Well-structured report"],
        }
        mock_get_client.return_value = mock_client

        state = _make_state(
            final_report="## Report\nSome report content.",
            extraction_results=[{"population": "test"}],
            analysis_results={"themes": ["t1"]},
        )
        result = qa_node(state)

        assert result["current_step"] == "quality_assurance"
        assert result["qa_score"] == 0.85
        assert len(result["qa_checks"]) > 0

    @patch("agents.qa_agent.get_text_client")
    def test_fallback_on_llm_failure(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat_json.side_effect = Exception("LLM down")
        mock_get_client.return_value = mock_client

        state = _make_state(
            final_report="Report",
            extraction_results=[{"population": "test"}],
            analysis_results={"synthesis": "test"},
        )
        result = qa_node(state)

        assert result["qa_score"] > 0.0


class TestPipeline:
    def test_state_has_all_fields(self):
        state = _make_state()
        required_fields = [
            "query",
            "papers",
            "research_plan",
            "extraction_results",
            "analysis_results",
            "vision_analysis",
            "final_report",
            "qa_score",
            "qa_checks",
            "current_step",
        ]
        for field in required_fields:
            assert field in state
