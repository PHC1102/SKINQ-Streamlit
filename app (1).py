import streamlit as st
from transformers import AutoImageProcessor, AutoModelForImageClassification
import torch
from PIL import Image

@st.cache_resource
def load_model():
    model_name = "Jayanth2002/dinov2-base-finetuned-SkinDisease"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    return processor, model

processor, model = load_model()

st.title("🩺 Skin Disease Classifier (DINOv2 Fine-tuned)")

uploaded_file = st.file_uploader("Upload ảnh da cần chẩn đoán", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Ảnh bạn đã upload", use_column_width=True)

    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=-1)

    topk = torch.topk(probs, k=3)
    st.subheader("🔍 Kết quả dự đoán:")
    results = []
    for i in range(3):
        label_id = topk.indices[0][i].item()
        score = topk.values[0][i].item()
        label = model.config.id2label[label_id]
        results.append((label, f"{score:.4f}"))
    st.table(results)
