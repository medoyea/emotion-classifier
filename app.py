import streamlit as st
from transformers import pipeline

# Replace with the model ID printed at the end of the notebook.
MODEL_ID = "medoyea/distilbert-emotion"


@st.cache_resource
def load_model():
    return pipeline("text-classification", model=MODEL_ID, top_k=None)


st.title("Emotion Classifier")
st.write(
    "Enter an English sentence. The model predicts one of six emotions: "
    "sadness, joy, love, anger, fear or surprise."
)

text = st.text_area("Text", max_chars=500)

if st.button("Classify"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Classifying..."):
            # The uncased tokenizer lowercases the input automatically.
            scores = load_model()([text.strip()], truncation=True, max_length=128)[0]
        scores = sorted(scores, key=lambda s: s["score"], reverse=True)
        st.subheader(f"Prediction: {scores[0]['label']}")
        st.table(
            [{"Emotion": s["label"], "Probability": f"{s['score']:.1%}"} for s in scores]
        )
