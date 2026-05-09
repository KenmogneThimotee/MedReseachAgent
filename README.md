# MedResearchAgent

Multi-agent AI system that automates systematic medical literature reviews, reducing research time from months to hours.

## Environment Configuration

Copy `.env` and customize settings:

```bash
cp .env .env.local
```

Key environment variables:
- `USE_MOCK=true` - Use regex-based extraction (no GPU needed)
- `USE_MOCK=false` - Use full LLM models (requires AMD MI300X/GPU)
- `USE_LANGGRAPH=true` - Enable LangGraph orchestration
- `HF_TOKEN` - Your Hugging Face token for model access

## Project Structure

```
medReseachAgent/
├── agents/
│   ├── coordinator_agent.py    ✓ Task planning
│   ├── extraction_agent.py      ✓ PICO extraction
│   ├── analysis_agent.py        ✓ Meta-analysis
│   ├── vision_agent.py          ✓ Chart analysis
│   └── qa_agent.py              ✓ Report validation
├── utils/pdf_extractor.py       ✓ PDF text/image extraction
├── tests/test_system.py         ✓ Unit tests
├── main_graph.py                ✓ Orchestration
├── app.py                       ✓ Gradio web interface
├── config.py                    ✓ Configuration loader
├── state.py                     ✓ Type definitions
├── .env                         ✓ Environment variables
└── requirements.txt
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For AMD hardware
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
```

## Usage

```bash
# Run pipeline (mock mode)
python main_graph.py

# Web interface
python app.py

# Run tests
pytest tests/
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| EXTRACTION_MODEL | Qwen/Qwen2.5-7B-Instruct | LLM for PICO extraction |
| VISION_MODEL | Qwen/Qwen2-VL-7B-Instruct | Multimodal for charts |
| USE_MOCK | true | Use mock mode without models |
| USE_LANGGRAPH | true | Use LangGraph orchestration |
| HF_TOKEN | - | Hugging Face API token |
| HOST | 0.0.0.0 | Server host |
| PORT | 7860 | Server port |