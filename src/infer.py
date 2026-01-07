from __future__ import annotations

import numpy as np
import onnxruntime as ort

def softmax(logits: np.ndarray) -> np.ndarray:
    """
    안정적인 softmax: exp 오버플로 방지 위해 max를 빼줌
    """
    logits = logits - np.max(logits)
    exp_x = np.exp(logits)
    return exp_x / np.sum(exp_x)

def predict(session: ort.InferenceSession, x: np.ndarray) -> tuple[int, float, np.ndarray]:
    """
    ONNX 세션으로 예측 수행
    반환:
      pred: 예측 숫자 (0~9)
      conf: 예측 확률(최대값)
      probs: 10개 클래스 확률
    """
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    y = session.run([output_name], {input_name: x})[0]  # 보통 (1,10)
    logits = y[0]
    probs = softmax(logits)

    pred = int(np.argmax(probs))
    conf = float(np.max(probs))
    return pred, conf, probs
