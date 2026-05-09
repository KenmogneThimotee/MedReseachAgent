import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    TEXT_MODEL = os.getenv("TEXT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    ANALYSIS_MODEL = os.getenv("ANALYSIS_MODEL", "Qwen/Qwen2.5-32B-Instruct")
    VISION_MODEL = os.getenv("VISION_MODEL", "Qwen/Qwen2-VL-7B-Instruct")

    VLLM_TEXT_URL = os.getenv("VLLM_TEXT_URL", "http://localhost:8000/v1")
    VLLM_ANALYSIS_URL = os.getenv("VLLM_ANALYSIS_URL", "http://localhost:8001/v1")
    VLLM_VISION_URL = os.getenv("VLLM_VISION_URL", "http://localhost:8002/v1")

    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2048"))
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
    TIMEOUT = int(os.getenv("TIMEOUT", "120"))

    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "7860"))


config = Config()
