import base64
import logging
from state import ResearchState
from utils.llm_client import LLMClient
from config import config

logger = logging.getLogger(__name__)


def vision_node(state: ResearchState) -> ResearchState:
    state["current_step"] = "vision_analysis"

    client = LLMClient(
        base_url=config.VLLM_VISION_URL,
        model=config.VISION_MODEL,
    )
    vision_results = []

    for paper in state.get("papers", []):
        for image_path in paper.get("images", []):
            try:
                image_url = _encode_image(image_path)
                description = client.vision_chat(
                    text=(
                        "Analyze this medical chart or figure. Describe:\n"
                        "1. What type of chart/figure this is\n"
                        "2. Key findings and trends shown\n"
                        "3. Clinical significance\n\n"
                        "Be specific about data points, axes, and statistical information visible."
                    ),
                    image_urls=[image_url],
                )
                vision_results.append(
                    {
                        "image_path": image_path,
                        "description": description,
                        "key_findings": _extract_findings(description),
                    }
                )
                logger.info("Vision analysis complete for %s", image_path)
            except Exception as e:
                logger.error("Vision analysis failed for %s: %s", image_path, e)
                vision_results.append(
                    {
                        "image_path": image_path,
                        "description": f"Analysis failed: {e}",
                        "key_findings": [],
                    }
                )

    state["vision_analysis"] = vision_results
    return state


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    ext = image_path.lower().split(".")[-1]
    mime_map = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
    }
    mime = mime_map.get(ext, "image/png")

    return f"data:{mime};base64,{encoded}"


def _extract_findings(description: str) -> list:
    if not description:
        return []

    lines = description.split("\n")
    findings = []
    for line in lines:
        line = line.strip()
        if line and (
            line.startswith("-")
            or line.startswith("*")
            or line.startswith(("1.", "2.", "3.", "4.", "5."))
        ):
            clean = line.lstrip("-*0123456789. ").strip()
            if clean:
                findings.append(clean)

    if not findings and description:
        sentences = description.split(".")
        findings = [s.strip() for s in sentences[:3] if s.strip()]

    return findings[:10]
