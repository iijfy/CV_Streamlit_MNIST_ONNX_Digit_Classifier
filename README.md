![데모 이미지](assets/demo.png)

# 📝 CV_Streamlit_MNIST_ONNX_Digit_Classifier

Streamlit 캔버스에 손으로 숫자를 그리면, **MNIST ONNX 모델**이 0~9 중 어떤 숫자인지 **실시간으로 예측**해주는 웹앱입니다.  
전처리 결과(28x28)를 함께 보여주고, **0~9 확률을 막대 차트로 시각화**하며, **그린 이미지/예측 결과를 디스크에 저장**합니다.

---

## 📌 1. 프로젝트 목표

- 사용자가 웹 화면에서 숫자를 직접 그릴 수 있게 UI 구성(Streamlit Canvas)
- 캔버스 이미지를 모델 입력 형식(MNIST)으로 전처리하여 추론
- 예측 결과를 확률 형태로 시각화(0~9 bar chart)
- 입력 이미지와 예측 결과를 저장하여 기록(디스크 저장소)
- Streamlit rerun 환경에서도 느려지지 않게 **모델 세션 캐싱** 적용

---

## 2. 전체 파이프라인

- 입력: Streamlit 캔버스에 숫자 그리기 (RGBA 이미지)
- 전처리:
  - RGBA → 그레이스케일(L)
  - 숫자 영역 중심 crop(옵션)
  - 28x28 resize
  - 0~1 정규화
  - (1,1,28,28)로 shape 맞추기
- 추론:
  - ONNX Runtime으로 logits 추론
  - softmax로 확률 변환
- 출력:
  - Top-1 예측 숫자 + confidence
  - 0~9 확률 막대 그래프
- 저장:
  - 원본 캔버스 이미지(raw)
  - 전처리 28x28 이미지
  - 예측값/확률/전체 확률 기록(csv)

---

## 3. 실행 환경

- Python: (본인 환경에 맞춰 기입)
- UI: Streamlit
- Model Runtime: ONNX Runtime
- Model: MNIST ONNX (mnist-8.onnx)

---

## 4. 프로젝트 구조

- app.py: Streamlit UI 엔트리포인트
- src/
  - model.py: 모델 경로 관리 + ONNX 세션 로드
  - preprocess.py: 캔버스 이미지 전처리(28x28, 정규화, shape 변환)
  - infer.py: 추론 + softmax + pred/conf 계산
  - storage.py: 이미지/결과 디스크 저장(records.csv + png)
- models/
  - mnist-8.onnx: MNIST ONNX 모델 파일
- saved_images/
  - records.csv: 저장 기록
  - images/: 저장 이미지들(raw/28x28)

---

## 5. 설치

가상환경(또는 conda 환경)에서 requirements 설치를 권장합니다.

```bash
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
```

## 6. Streamlit 실행
```bash
python -m streamlit run app.py
```

## 7. 이미지 저장 기능
 saved_images/
  records.csv
  images/
    *_raw.png
    *_28.png

## 8. 결과 요약 
- 대부분의 숫자는 잘 예측하는 편이었으나, 숫자 7은 1, 9와 헷갈리는 경우가 상대적으로 자주 발생하였습니다. 
- 손글씨 7은 사람마다 형태가 다양하고 28x28로 축소되는 과정에서 특징이 단순화 되지 않았나 생각합니다. 
- 색상 반전을 주면 오히려 더 인식률이 떨어지는 현상을 발견 하였습니다. 

## 9. 개선 후보
- 전처리를 개선하는 방법
    1. crop 기준을 더 안정적으로 적용
    2. resize 전 패딩을 더 자연스럽게 적용
    3. 숫자 바운딩박스를 더 정확히 잡기

- 입력 품질을 개선 
    1. 펜 굵기
    2. 캔버스 크기

- 데이터 기반 발전
    1. 사용자가 저장한 이미지를 데이터로 모아서 잘 인식하지 못하는 특정 숫자만 추가 개선하는 방법

