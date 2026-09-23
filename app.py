from pathlib import Path

import streamlit as st
from PIL import Image

from predict import load_model, predict_image


st.set_page_config(
    page_title="Computer Vision Image Classifier",
    page_icon="🖼️",
    layout="centered",
)

st.title("Computer Vision Image Classifier")
st.write(
    "Upload an image and classify it using either the custom CNN "
    "or a transfer-learning ResNet18 model trained on CIFAR-10."
)

model_label = st.selectbox(
    "Choose a model",
    options=["Custom CNN", "ResNet18 Transfer Learning"],
)

model_name = "custom" if model_label == "Custom CNN" else "resnet"
checkpoint_path = Path("saved_models") / f"{model_name}_best.pth"

if not checkpoint_path.exists():
    st.warning(
        f"Model checkpoint is missing: `{checkpoint_path}`\n\n"
        f"Train it first with:\n\n"
        f"`python train.py --model {model_name}`"
    )

uploaded_file = st.file_uploader(
    "Upload a JPG or PNG image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True,
    )

    if st.button("Classify image", type="primary"):
        if not checkpoint_path.exists():
            st.error("Train the selected model before classification.")
        else:
            with st.spinner("Running inference..."):
                model = load_model(model_name)
                results = predict_image(
                    image=image,
                    model=model,
                    model_name=model_name,
                    top_k=3,
                )

            best = results[0]

            st.success(
                f"Prediction: **{best['class']}** "
                f"({best['confidence']:.2%} confidence)"
            )

            st.subheader("Top predictions")

            for result in results:
                st.write(
                    f"**{result['class']}** — "
                    f"{result['confidence']:.2%}"
                )
                st.progress(result["confidence"])

st.divider()
st.caption(
    "Dataset: CIFAR-10 | Framework: PyTorch | "
    "UI: Streamlit | Transfer model: ResNet18"
)
