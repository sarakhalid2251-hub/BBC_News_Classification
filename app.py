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

st.title("📰 AI-Based News Classification")
st.subheader("Natural Language Processing & Machine Learning")

st.write(
    "This system classifies news articles into five categories "
    "using SVM and Random Forest algorithms."
)

st.divider()

article = st.text_area(
    "Enter your news article",
    height=220,
    placeholder="Paste your news article here..."
)

uploaded_file = st.file_uploader(
    "Or upload a TXT file",
    type=["txt"]
)

if uploaded_file is not None:
    article = uploaded_file.read().decode(
        "utf-8", errors="ignore"
    )

model_choice = st.selectbox(
    "Choose Classification Model",
    ["SVM", "Random Forest", "Compare Both"]
)

if st.button("Classify News", type="primary"):
    if not article or not article.strip():
        st.warning("Please enter or upload a news article.")

    else:
        cleaned = clean_text(article)
        features = tfidf.transform([cleaned])

        st.divider()
        st.header("Classification Results")

        if model_choice == "SVM":
            result = svm_model.predict(features)[0]
            st.success(f"Predicted Category: {result.title()}")

        elif model_choice == "Random Forest":
            result = rf_model.predict(features)[0]
            probabilities = rf_model.predict_proba(features)[0]
            confidence = max(probabilities) * 100

            st.success(f"Predicted Category: {result.title()}")
            st.metric("Prediction Probability", f"{confidence:.2f}%")

        else:
            svm_result = svm_model.predict(features)[0]
            rf_result = rf_model.predict(features)[0]

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("SVM Prediction")
                st.success(svm_result.title())

            with col2:
                st.subheader("Random Forest Prediction")
                st.success(rf_result.title())

            if svm_result == rf_result:
                st.info("Both models agree on the category!")
            else:
                st.warning("Both models predicted different categories.")

        st.divider()
        st.header("Article Analysis")

        words = cleaned.split()
        sentences = re.split(r"[.!?]+", article)
        sentences = [s for s in sentences if s.strip()]

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Words", len(words))
        col2.metric("Total Sentences", len(sentences))
        col3.metric("Characters", len(article))

        st.subheader("Important Keywords")

        feature_names = tfidf.get_feature_names_out()
        scores = features.toarray()[0]

        top_indices = scores.argsort()[-5:][::-1]
        keywords = [
            feature_names[i]
            for i in top_indices
            if scores[i] > 0
        ]

        if keywords:
            st.write(", ".join(keywords))
        else:
            st.write("No important keywords found.")

st.divider()

st.subheader("Available News Categories")

col1, col2, col3, col4, col5 = st.columns(5)

col1.write("💼 Business")
col2.write("🎬 Entertainment")
col3.write("🏛️ Politics")
col4.write("⚽ Sport")
col5.write("💻 Tech")

st.divider()
st.caption("AI Semester Project | NLP | SVM | Random Forest")
