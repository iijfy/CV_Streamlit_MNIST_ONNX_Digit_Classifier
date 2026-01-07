from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

def preprocess_canvas_image(
    image_rgba: np.ndarray,
    invert: bool = False,
    center_crop: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    streamlit-drawable-canvas가 주는 RGBA 이미지 -> MNIST 입력 텐서로 변환

    입력:
      image_rgba: (H, W, 4) RGBA numpy array

    출력:
      x: (1, 1, 28, 28) float32, 0~1 정규화 -> 모델 입력
      preview_28: (28, 28) uint8 -> 화면 표시용
    """
    if image_rgba is None:
        return None, None

    # RGBA numpy -> PIL
    img = Image.fromarray(image_rgba.astype(np.uint8), mode="RGBA")

    # 그레이스케일로 변환(L)
    img = img.convert("L")

    # 필요 시 반전 (배경/글씨가 뒤집힌 경우 대비)
    if invert:
        img = ImageOps.invert(img)

    # "숫자 부분만" 중심으로 자르기 -> 안 하면: 캔버스 여백이 너무 커서 숫자가 작게 들어가 정확도 떨어질 수 있음
    if center_crop:
        arr = np.array(img)
        # 아주 어두운 픽셀은 배경이라고 가정하고, 임계값으로 숫자 영역 찾기
        # invert 여부에 따라 숫자가 밝을 수도/어두울 수도 있는데, 여기서는 "밝은 쪽이 숫자"라고 가정하기 쉬움 -> invert=False일 때는 숫자가 밝음
        thresh = 20
        ys, xs = np.where(arr > thresh)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = xs.min(), xs.max()
            y0, y1 = ys.min(), ys.max()
            # 너무 딱 붙게 자르면 잘릴 수 있으니 padding 조금 줌
            pad = 10
            x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
            x1 = min(arr.shape[1] - 1, x1 + pad); y1 = min(arr.shape[0] - 1, y1 + pad)
            img = img.crop((x0, y0, x1 + 1, y1 + 1))

    # 28x28로 리사이즈 (MNIST 고정)
    img_28 = img.resize((28, 28))

    # numpy 변환 + 정규화(0~1) + shape 맞추기
    preview_28 = np.array(img_28).astype(np.uint8)            # 화면 표시용
    x = preview_28.astype(np.float32) / 255.0                 # 모델 입력용 0~1
    x = x[np.newaxis, np.newaxis, :, :]                       # (1,1,28,28)

    return x, preview_28
