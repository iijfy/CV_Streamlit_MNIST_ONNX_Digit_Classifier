from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import pandas as pd
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVE_ROOT = PROJECT_ROOT / "saved_images"
IMG_DIR = SAVE_ROOT / "images"
CSV_PATH = SAVE_ROOT / "records.csv"

def ensure_storage():
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        # 빈 CSV 틀 만들기
        df = pd.DataFrame(columns=[
            "timestamp",
            "raw_path",
            "pre28_path",
            "pred",
            "conf",
            "probs_json",
        ])
        df.to_csv(CSV_PATH, index=False)

def save_record(
    canvas_rgba: np.ndarray,
    preview_28: np.ndarray,
    pred: int,
    conf: float,
    probs: np.ndarray,
) -> None:
    """
    1) 원본 캔버스 이미지(대개 280x280 RGBA)를 PNG로 저장
    2) 전처리 28x28을 PNG로 저장
    3) 메타데이터를 records.csv에 append
    """
    ensure_storage()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    raw_path = IMG_DIR / f"{ts}_raw.png"
    pre28_path = IMG_DIR / f"{ts}_28.png"

    # canvas_rgba 저장
    Image.fromarray(canvas_rgba.astype(np.uint8), mode="RGBA").save(raw_path)

    # preview_28 저장 (그레이스케일)
    Image.fromarray(preview_28.astype(np.uint8), mode="L").save(pre28_path)

    # CSV에 추가
    df = pd.read_csv(CSV_PATH)
    new_row = {
        "timestamp": ts,
        "raw_path": str(raw_path.relative_to(PROJECT_ROOT)),
        "pre28_path": str(pre28_path.relative_to(PROJECT_ROOT)),
        "pred": pred,
        "conf": conf,
        "probs_json": json.dumps(probs.tolist(), ensure_ascii=False),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(CSV_PATH, index=False)

def load_records(limit: int = 30) -> pd.DataFrame:
    """
    저장된 기록을 최근 것부터 limit개 로드
    """
    ensure_storage()
    df = pd.read_csv(CSV_PATH)
    if len(df) == 0:
        return df
    # timestamp는 문자열이지만 저장 형식이 정렬 가능한 형태(YYYYMMDD_...)라서 정렬 OK
    df = df.sort_values("timestamp", ascending=False).head(limit)
    return df
