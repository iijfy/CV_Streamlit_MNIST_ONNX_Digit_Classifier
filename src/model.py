from __future__ import annotations

from pathlib import Path
import requests
import onnxruntime as ort

# 프로젝트 루트 경로 잡기 (vscode/docker/streamlit 실행 위치가 달라도 안정적)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "mnist-8.onnx"

# 모델이 없을 때 다운로드용 URL
MNIST_ONNX_RAW_URL = "https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-8.onnx"


def ensure_model_exists() -> Path:
  
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        return MODEL_PATH

    # 로컬에 없으면 다운로드
    r = requests.get(MNIST_ONNX_RAW_URL, timeout=30)
    r.raise_for_status()
    MODEL_PATH.write_bytes(r.content)

    return MODEL_PATH


def load_onnx_session(model_path: Path) -> ort.InferenceSession:
    """
    ONNX Runtime 세션 로드.
    세션은 무겁기 때문에 Streamlit에서 캐싱해서 재사용하는 게 핵심.
    """
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
