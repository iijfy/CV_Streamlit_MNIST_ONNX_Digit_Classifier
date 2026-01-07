from __future__ import annotations

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from streamlit_drawable_canvas import st_canvas

from src.model import ensure_model_exists, load_onnx_session
from src.preprocess import preprocess_canvas_image
from src.infer import predict
from src.storage import save_record, load_records, PROJECT_ROOT

# 모델 세션 캐싱: Streamlit rerun 되어도 세션은 재사용
@st.cache_resource
def get_session():
    model_path = ensure_model_exists()
    return load_onnx_session(model_path)

st.set_page_config(page_title="MNIST 손글씨 인식", layout="wide")
st.title("✍️ 손글씨 숫자 인식 (MNIST ONNX + Streamlit)")

# 사이드바: 전처리 옵션 -> 디버깅
st.sidebar.header("전처리 옵션")
invert = st.sidebar.checkbox("색상 반전(invert)", value=False)
center_crop = st.sidebar.checkbox("숫자 중심으로 자르기", value=True)
stroke_width = st.sidebar.slider("펜 굵기", 6, 24, 12)

sess = get_session()

# 4개 영역 컬럼 배치
col1, col2, col3, col4 = st.columns([1.2, 1, 1, 1.4])

with col1:
    st.subheader("1) 입력 캔버스")
    st.caption("마우스로 0~9 숫자를 그려보세요.")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=stroke_width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

# 공통: 캔버스 입력이 있을 때만 전처리/추론
x = None
preview_28 = None
pred = None
conf = None
probs = None

if canvas_result.image_data is not None:
    x, preview_28 = preprocess_canvas_image(
        canvas_result.image_data,
        invert=invert,
        center_crop=center_crop,
    )
    # 완전 공백이면 x가 만들어져도 의미가 없을 수 있음(숫자 영역 못 찾으면 그냥 리사이즈 됨)
    if x is not None:
        pred, conf, probs = predict(sess, x)

with col2:
    st.subheader("2) 전처리 이미지 표시")
    if preview_28 is None:
        st.info("왼쪽 캔버스에 숫자를 그려주세요.")
    else:
        st.image(preview_28, caption="모델 입력(28x28)", width=200)

with col3:
    st.subheader("3) 모델 추론 결과")
    if probs is None:
        st.info("숫자를 그리면 예측 확률이 표시됩니다.")
    else:
        st.markdown(f"**예측 숫자:** `{pred}`")
        st.markdown(f"**확률(confidence):** `{conf:.4f}`")

        df = pd.DataFrame({"digit": list(range(10)), "prob": probs})
        st.bar_chart(df.set_index("digit"))

with col4:
    st.subheader("4) 이미지 저장소 (디스크 저장)")
    st.caption("저장 버튼을 누르면 이미지/결과가 saved_images/에 저장됩니다.")

    # 저장 버튼
    if st.button("현재 이미지 저장", use_container_width=True):
        if canvas_result.image_data is None or preview_28 is None or probs is None:
            st.warning("저장할 이미지가 없어요. 먼저 숫자를 그려주세요.")
        else:
            save_record(
                canvas_rgba=canvas_result.image_data,
                preview_28=preview_28,
                pred=pred,
                conf=conf,
                probs=probs,
            )
            st.success("저장 완료! 아래 목록에 추가됐어요.")

    # 저장 목록 표시
    records = load_records(limit=20)
    if len(records) == 0:
        st.caption("아직 저장된 기록이 없어요.")
    else:
        # 테이블(메타정보)
        show_df = records[["timestamp", "pred", "conf"]].copy()
        st.dataframe(show_df, use_container_width=True, height=220)

        # 이미지 미리보기(최근 몇 개)
        st.markdown("**최근 저장 이미지 미리보기**")
        for _, row in records.head(6).iterrows():
            pre_path = PROJECT_ROOT / row["pre28_path"]
            if pre_path.exists():
                img = Image.open(pre_path)
                st.image(img, width=90, caption=f"pred={int(row['pred'])}, conf={float(row['conf']):.3f}")
