from pathlib import Path
import joblib
import streamlit as st
import pandas as pd
from preprocessing import clean_text
from linguistic_analysis import analyze_text

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_emotion_model.joblib"
INFO_PATH = ROOT / "models" / "model_info.json"

st.set_page_config(page_title="Emotion Detection NLP", page_icon="💬", layout="wide")
st.title("💬 Fine-Grained Emotion Detection")
st.write("Enter an English sentence to predict its emotion category.")
st.caption("Student: Ariba Latif | FA24-BBD-095")

if not MODEL_PATH.exists():
    st.error("Trained model not found. First run: python train_model.py")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
text = st.text_area(
    "Enter text",
    placeholder="Example: I am so excited because I finally achieved my goal.",
    height=130
)

if st.button("Analyze Emotion", type="primary"):
    if not text.strip():
        st.warning("Please enter a sentence first.")
    else:
        processed = clean_text(text)
        prediction = model.predict([processed])[0]
        st.success(f"Predicted emotion: **{prediction}**")
        st.subheader("Preprocessed text")
        st.write(processed if processed else "(No tokens remained after preprocessing.)")

        st.subheader("Linguistic analysis (POS and NER)")
        tokens, tags, entities = analyze_text(text)
        if tags:
            st.dataframe(pd.DataFrame(tags, columns=["Token", "POS Tag"]),
                         use_container_width=True)
        else:
            st.info("POS tagging could not be completed; check NLTK resources.")
        if entities and isinstance(entities[0], tuple) and entities[0][0] != "NER/POS resource issue":
            st.write("Named entities:", entities)
        elif entities:
            st.info(str(entities[0][1]))

st.divider()
st.subheader("Model evaluation")
comparison_path = ROOT / "outputs" / "model_comparison.csv"
cm_path = ROOT / "outputs" / "confusion_matrix.png"
if comparison_path.exists():
    st.dataframe(pd.read_csv(comparison_path), use_container_width=True)
if cm_path.exists():
    st.image(str(cm_path), caption="Confusion matrix of the selected model")
st.caption("Evaluation files appear after running train_model.py.")
