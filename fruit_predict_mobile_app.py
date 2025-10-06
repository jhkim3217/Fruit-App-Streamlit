########################
# Streamlit을 이용한 AI 앱 
########################
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import vgg16
from torchvision import transforms
import urllib.request
import os

# ——————————————
# 1) 클래스 라벨
DATA_LABELS = [
    "freshapples", "freshbanana", "freshoranges",
    "rottenapples", "rottenbanana", "rottenoranges"
]

# 2) 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ——————————————
# 3) 모델 로드 (캐시 사용)
@st.cache_resource
def load_model():
    model_path = "model/model_vgg16-10-epoch.pth"
    os.makedirs("model", exist_ok=True)

    # 파일이 없으면 HF의 resolve 엔드포인트로 다운로드
    if not os.path.exists(model_path):
        url = (
            "https://huggingface.co/"
            "jhkim3217/fruit-cls-model-vgg16/"
            "resolve/main/model_vgg16-10-epoch.pth"
        )
        with st.spinner("모델 다운로드 중..."):
            try:
                urllib.request.urlretrieve(url, model_path)
            except Exception as e:
                st.error(f"모델 다운로드 실패: {e}")
                return None

    # 4) state_dict 로드 (pickle 에러 방지)
    try:
        state_dict = torch.load(model_path, map_location=device)
    except Exception as e:
        st.error(f"torch.load 실패: {e}")
        return None

    # 5) 아키텍처 재생성 후 가중치 삽입
    model = nn.Sequential(
        vgg16(weights=None).features,
        nn.Flatten(),
        nn.ReLU(),
        nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU()
        ),
        nn.Linear(4096, 500),
        nn.ReLU(),
        nn.Linear(500, len(DATA_LABELS))
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

# ——————————————
# 6) 이미지 전처리
def preprocess_image(img: Image.Image) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )
    ])
    return transform(img.convert("RGB")).unsqueeze(0).to(device)

# ——————————————
# 7) Streamlit UI 설정
st.set_page_config(
    page_title="Fruit Freshness Classifier",
    layout="centered"
)
st.markdown(
    '<h4>🍎🍊 AI Fruit Freshness Classifier with VGG-16 Transfer Learning</h4>',
    unsafe_allow_html=True
)
st.write("이미지를 업로드하거나 📷 카메라로 촬영하여 신선도를 예측합니다.")

# 8) 카메라 및 파일 업로드
camera_file = st.camera_input("📷 카메라로 촬영하기")
upload_file = st.file_uploader("또는 이미지 업로드", type=["jpg", "jpeg", "png"])
input_file = camera_file or upload_file

if input_file:
    image = Image.open(input_file)
    st.image(image, caption="입력 이미지", use_container_width=True)

    if st.button("예측하기"):
        model = load_model()
        if model is None:
            st.stop()

        # 7) 예측 수행
        with torch.no_grad():
            out = model(preprocess_image(image))
            probs = torch.softmax(out, 1).squeeze().cpu().numpy()

        pred_label = DATA_LABELS[probs.argmax()]
        st.success(f"예측된 클래스: **{pred_label}**")

        # 8) 확률 시각화 (Streamlit 내장 차트)
        chart_data = {label: float(p * 100) for label, p in zip(DATA_LABELS, probs)}
        st.bar_chart(chart_data)
