import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="AI News Classifier",
    page_icon="📰",
    layout="centered"
)

@st.cache_resource
def load_models():
    svm = joblib.load("svm_model.pkl")
    rf = joblib.load("rf_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return svm, rf, tfidf

svm_model, rf_model, tfidf = load_models()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

st.title("📰 AI-Based News Classification")
st.subheader("Using Natural Language Processing (NLP)")

st.write("Enter or upload a news article to predict its category.")

article = st.text_area(
    "Enter News Article",
    height=200
)

uploaded_file = st.file_uploader(
    "Upload a TXT file",
    type=["txt"]
)

if uploaded_file is not None:
    article = uploaded_file.read().decode(
        "utf-8", errors="ignore"
    )

model_choice = st.selectbox(
    "Select Model",
    ["SVM", "Random Forest", "Compare Both"]
)

if st.button("Classify News"):
    if not article or not article.strip():
        st.warning("Please enter or upload an article.")
    else:
        cleaned = clean_text(article)
        features = tfidf.transform([cleaned])

        st.subheader("Classification Result")

        if model_choice == "SVM":
            result = svm_model.predict(features)[0]
            st.success(f"Predicted Category: {result.title()}")

        elif model_choice == "Random Forest":
            result = rf_model.predict(features)[0]
            st.success(f"Predicted Category: {result.title()}")

        else:
            svm_result = svm_model.predict(features)[0]
            rf_result = rf_model.predict(features)[0]

            col1, col2 = st.columns(2)

            col1.metric("SVM", svm_result.title())
            col2.metric("Random Forest", rf_result.title())

            if svm_result == rf_result:
                st.success("Both models agree!")
            else:
                st.warning("Models predicted different categories.")

st.divider()
st.caption("NLP and Machine Learning Semester Project")
