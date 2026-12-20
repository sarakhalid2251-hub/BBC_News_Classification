import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="AI News Classification",
    page_icon="📰",
    layout="wide"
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

def classify_article(article, model_choice):
    cleaned = clean_text(article)
    features = tfidf.transform([cleaned])

    if model_choice == "SVM":
        result = svm_model.predict(features)[0]
        return result.title(), None

    elif model_choice == "Random Forest":
        result = rf_model.predict(features)[0]
        probabilities = rf_model.predict_proba(features)[0]
        confidence = max(probabilities) * 100
        return result.title(), confidence

    else:
        svm_result = svm_model.predict(features)[0]
        rf_result = rf_model.predict(features)[0]
        return svm_result.title(), rf_result.title()


st.title("📰 AI-Based News Classification")
st.subheader("Natural Language Processing & Machine Learning")

st.write(
    "Classify news articles using SVM and Random Forest."
)

st.divider()

st.header("1. Enter News Through Text")

text_article = st.text_area(
    "Write or paste your news article",
    height=180,
    placeholder="Enter your news article here..."
)

st.divider()

st.header("2. Upload News File")

uploaded_file = st.file_uploader(
    "Upload a TXT news article",
    type=["txt"]
)

file_article = ""

if uploaded_file is not None:
    file_article = uploaded_file.read().decode(
        "utf-8", errors="ignore"
    )
    st.success("News file uploaded successfully!")

st.divider()

model_choice = st.selectbox(
    "Select Model",
    ["SVM", "Random Forest", "Compare Both"]
)

if st.button("Classify News", type="primary"):

    if not text_article.strip() and not file_article.strip():
        st.warning("Please enter text or upload a news file.")

    else:
        st.header("Classification Results")

        if text_article.strip():
            st.subheader("Text Box News")

            result, extra = classify_article(
                text_article, model_choice
            )

            if model_choice == "Compare Both":
                col1, col2 = st.columns(2)
                col1.metric("SVM Prediction", result)
                col2.metric("Random Forest Prediction", extra)

            else:
                st.success(f"Predicted Category: {result}")
                if extra is not None:
                    st.metric("Prediction Probability", f"{extra:.2f}%")

        if file_article.strip():
            st.divider()
            st.subheader("Uploaded File News")

            result, extra = classify_article(
                file_article, model_choice
            )

            if model_choice == "Compare Both":
                col1, col2 = st.columns(2)
                col1.metric("SVM Prediction", result)
                col2.metric("Random Forest Prediction", extra)

            else:
                st.success(f"Predicted Category: {result}")
                if extra is not None:
                    st.metric("Prediction Probability", f"{extra:.2f}%")

st.divider()

st.header("Available News Categories")

col1, col2, col3, col4, col5 = st.columns(5)

col1.write("💼 Business")
col2.write("🎬 Entertainment")
col3.write("🏛️ Politics")
col4.write("⚽ Sport")
col5.write("💻 Tech")

st.divider()
st.caption("AI Semester Project | NLP | SVM | Random Forest")
