import streamlit as st
import torch
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from src.model import ResNetTransformer
from datetime import datetime


# ================= CONFIGURATION =================

st.set_page_config(
    page_title="SkinAI | Intelligent Skin Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEVICE = torch.device("cpu")
MODEL_REPO_ID = "Navadiya/SkinAI-Model"
MODEL_FILENAME = "finetuned_best_model.pth"

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

CLASS_DESCRIPTIONS = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevi",
    "BCC": "Basal Cell Carcinoma",
    "AKIEC": "Actinic Keratoses / Intraepithelial Carcinoma",
    "BKL": "Benign Keratosis-like Lesions",
    "DF": "Dermatofibroma",
    "VASC": "Vascular Lesions"
}

torch.set_num_threads(8)

# ================= SESSION STATE =================

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "history" not in st.session_state:
    st.session_state.history = []

if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0


def reset_analysis():
    st.session_state.prediction = None
    st.session_state.upload_version += 1


# ================= CUSTOM DESIGN =================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #081321;
    color: #E8F0F7;
}

[data-testid="stHeader"] {
    background: rgba(8,19,33,0.95);
}

[data-testid="stSidebar"] {
    background: #101F30;
    border-right: 1px solid #20364A;
}

[data-testid="stSidebar"] * {
    color: #E8F0F7;
}

.main .block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg,#123449,#105B63,#123449);
    border: 1px solid #286777;
    border-radius: 22px;
    padding: 34px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #C5E6E7;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    color: #F1F7FC;
    font-size: 22px;
    font-weight: 700;
    margin: 24px 0 16px 0;
}

.metric-card {
    background: #11283B;
    border: 1px solid #28536A;
    border-radius: 16px;
    padding: 20px;
    min-height: 105px;
}

.metric-label {
    color: #9FB7C9;
    font-size: 13px;
    margin-bottom: 9px;
}

.metric-value {
    color: #62D7C5;
    font-size: 24px;
    font-weight: 800;
}

.panel {
    background: #112337;
    border: 1px solid #263F55;
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 18px;
}

.prediction-card {
    background: linear-gradient(135deg,#123B45,#125D61);
    border: 1px solid #32978F;
    border-radius: 18px;
    padding: 24px;
    margin: 12px 0 20px 0;
}

.prediction-class {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
}

.prediction-confidence {
    color: #74E3D0;
    font-size: 32px;
    font-weight: 800;
}

.prob-row {
    margin: 15px 0;
}

.prob-label {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    color: #DCE9F2;
    font-size: 13px;
    margin-bottom: 7px;
}

.prob-track {
    background: #263C50;
    height: 10px;
    border-radius: 20px;
    overflow: hidden;
}

.prob-fill {
    background: linear-gradient(90deg,#24B8A5,#72E3C9);
    height: 10px;
    border-radius: 20px;
}

.footer {
    text-align: center;
    color: #8298AA;
    font-size: 12px;
    padding: 25px 0 5px 0;
    border-top: 1px solid #20364A;
    margin-top: 35px;
}

.stButton > button {
    background: linear-gradient(90deg,#159B91,#22B9A7);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
    width: 100%;
}

.stButton > button:hover {
    background: #27C7B2;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #14283B;
    border: 1px dashed #3A7183;
    border-radius: 13px;
    padding: 12px;
}

h1, h2, h3 {
    color: #F1F7FC;
}

</style>
""", unsafe_allow_html=True)


# ================= MODEL =================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME
    )

    model = ResNetTransformer(
        num_classes=7,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint.get("epoch", "N/A")


# ================= PREPROCESSING =================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ================= PREDICTION =================

def predict_image(image, model):

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    scores = {
        CLASS_NAMES[i]: float(probabilities[i].item()) * 100
        for i in range(7)
    }

    return CLASS_NAMES[predicted_index], scores


# ================= SIDEBAR =================

with st.sidebar:

    st.markdown("# 🔬 SkinAI")
    st.caption("INTELLIGENT SKIN ANALYSIS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "📜 Prediction History",
            "🧠 About Model",
            "📊 Class Information"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### MODEL STATUS")
    st.markdown("🟢 **Experiment 1 Checkpoint**")
    st.caption("ResNet50 + Transformer")
    st.caption("CPU Inference")

    st.divider()

    st.caption("Academic Research Project")
    st.caption("Skin Lesion Classification")


# ================= DASHBOARD =================

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>SkinAI Intelligence Platform</h1>
        <p>AI-powered skin lesion image classification using a hybrid CNN–Transformer architecture.</p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">CLASS CATEGORIES</div>
            <div class="metric-value">07 Classes</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MODEL ARCHITECTURE</div>
            <div class="metric-value">CNN + Transformer</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">INFERENCE DEVICE</div>
            <div class="metric-value">CPU</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Image Analysis Workspace</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.markdown("### 📤 Upload Skin Image")
        st.write("Select a JPG, JPEG or PNG image for model analysis.")

        uploaded_file = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png"],
            key=f"skin_upload_{st.session_state.upload_version}"
        )

        image = None

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        analyze = st.button(
    "🔍 Analyze Image",
    disabled=uploaded_file is None,
    use_container_width=True
)

        # Use a separate action button to trigger inference.
        run_analysis = st.button(
            "Run Prediction",
            disabled=uploaded_file is None,
            use_container_width=True
        )

        if analyze and image is not None:

            try:
                with st.spinner("AI model is analyzing the image..."):

                    model, epoch = load_model()
                    predicted_class, scores = predict_image(image, model)

                result = {
                    "class": predicted_class,
                    "scores": scores,
                    "epoch": epoch,
                    "filename": uploaded_file.name,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }

                st.session_state.prediction = result
                st.session_state.history.insert(0, result.copy())

                st.success("Prediction completed.")

            except Exception as error:
                st.error(f"Prediction failed: {error}")

    with right:

        st.markdown("### 🧬 Prediction Results")

        result = st.session_state.prediction

        if result:

            predicted_class = result["class"]
            confidence = result["scores"][predicted_class]

            st.markdown(f"""
            <div class="prediction-card">
                <div class="metric-label">PREDICTED CLASS</div>
                <div class="prediction-class">{predicted_class}</div>
                <div class="metric-label">{CLASS_DESCRIPTIONS[predicted_class]}</div>
                <br>
                <div class="metric-label">MODEL SOFTMAX PROBABILITY</div>
                <div class="prediction-confidence">{confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Seven-Class Probability Distribution")

            sorted_scores = sorted(
                result["scores"].items(),
                key=lambda x: x[1],
                reverse=True
            )

            for name, value in sorted_scores:

                st.markdown(f"""
                <div class="prob-row">
                    <div class="prob-label">
                        <span><b>{name}</b> — {CLASS_DESCRIPTIONS[name]}</span>
                        <span>{value:.4f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill" style="width:{value}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                f"File: {result['filename']} | "
                f"Checkpoint epoch: {result['epoch']} | "
                f"Total probability: {sum(result['scores'].values()):.4f}%"
            )

            report_df = pd.DataFrame([
                {
                    "Class": name,
                    "Description": CLASS_DESCRIPTIONS[name],
                    "Probability (%)": value
                }
                for name, value in result["scores"].items()
            ])

            report_df.insert(0, "Image", result["filename"])
            report_df["Predicted Class"] = predicted_class
            report_df["Analysis Time"] = result["timestamp"]

            st.download_button(
                "⬇️ Download Prediction Report (CSV)",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name="SkinAI_Prediction_Report.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.button(
                "🔄 Reset Analysis",
                on_click=reset_analysis,
                use_container_width=True
            )

        else:
            st.info("Upload an image and select Run Prediction to view results.")

    st.warning(
        "Research demonstration only. This model is not a medical diagnostic "
        "tool. Predictions must not be used for medical decisions."
    )


# ================= PREDICTION HISTORY =================

elif page == "📜 Prediction History":

    st.markdown("""
    <div class="hero">
        <h1>Prediction History</h1>
        <p>Review predictions generated during the current application session.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.history

    if history:

        st.markdown(f"### Total analyses: {len(history)}")

        history_rows = []

        for index, item in enumerate(history, start=1):
            row = {
                "No.": index,
                "Image": item["filename"],
                "Predicted Class": item["class"],
                "Description": CLASS_DESCRIPTIONS[item["class"]],
                "Probability (%)": round(
                    item["scores"][item["class"]], 4
                ),
                "Analysis Time": item["timestamp"]
            }
            history_rows.append(row)

        history_df = pd.DataFrame(history_rows)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Complete History (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="SkinAI_Prediction_History.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear Prediction History"):
            st.session_state.history = []
            st.session_state.prediction = None
            st.rerun()

    else:
        st.info("No prediction history available in this session yet.")


# ================= ABOUT MODEL =================

elif page == "🧠 About Model":

    st.markdown("""
    <div class="hero">
        <h1>About SkinAI Model</h1>
        <p>Hybrid deep learning architecture for skin lesion image classification.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ResNet50 + Transformer Architecture")

    st.write(
        "The model combines convolutional feature extraction with "
        "Transformer-based sequence modelling to classify skin lesion images."
    )

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="panel">
            <h3>ResNet50 Feature Extractor</h3>
            <p>Extracts spatial and visual features from the input image.</p>
            <p>Input resolution: 224 × 224</p>
            <p>Feature channels: 2048</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
            <h3>Transformer Encoder</h3>
            <p>Processes projected image feature tokens.</p>
            <p>Encoder layers: 2</p>
            <p>Attention heads: 8</p>
            <p>Embedding dimension: 256</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Model Configuration")

    st.dataframe(
        pd.DataFrame({
            "Parameter": [
                "Architecture",
                "Input Image Size",
                "Number of Classes",
                "Checkpoint",
                "Experiment",
                "Device"
            ],
            "Value": [
                "ResNet50 + Transformer",
                "224 × 224",
                "7",
                "finetuned_best_model.pth",
                "Experiment 1",
                "CPU"
            ]
        }),
        use_container_width=True,
        hide_index=True
    )


# ================= CLASS INFORMATION =================

elif page == "📊 Class Information":

    st.markdown("""
    <div class="hero">
        <h1>Classification Categories</h1>
        <p>Seven output categories used by the trained research model.</p>
    </div>
    """, unsafe_allow_html=True)

    for code in CLASS_NAMES:

        st.markdown(f"""
        <div class="panel">
            <h3>{code}</h3>
            <p>{CLASS_DESCRIPTIONS[code]}</p>
        </div>
        """, unsafe_allow_html=True)


# ================= FOOTER =================

st.markdown("""
<div class="footer">
    SkinAI | ResNet50 + Transformer | Experiment 1 Fine-tuned Model<br>
    Academic Research Demonstration • CPU Inference<br>
    Not intended for clinical diagnosis
</div>
""", unsafe_allow_html=True)
