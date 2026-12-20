
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🔎",
    layout="wide"
)

# BACKGROUND IMAGE + CUSTOM DESIGN
st.markdown("""
<style>

.stApp {
    background-image:
    linear-gradient(
        rgba(8, 12, 30, 0.90),
        rgba(15, 12, 45, 0.92)
    ),
    url("https://images.unsplash.com/photo-1498050108023-c5249f4df085");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: white !important;
}

p, label {
    color: #e0e5ff;
}

section[data-testid="stSidebar"] {
    background: rgba(10, 15, 38, 0.95);
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(160,140,255,0.3);
    padding: 18px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
}

div[data-testid="stMetricValue"] {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(90deg, #6254db, #a34de5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: bold;
}

.stButton > button:hover {
    box-shadow: 0 5px 20px rgba(120,90,255,0.4);
    color: white;
}

.stTextArea textarea {
    background: rgba(255,255,255,0.08);
    color: red;
    border: 1px solid #8074ca;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 8px;
}

.stTabs [data-baseweb="tab"] {
    color: white;
}

#MainMenu, footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# HEADER
st.markdown("""
<div style="
    background:rgba(80,65,160,0.25);
    border:1px solid rgba(180,160,255,0.3);
    padding:28px;
    border-radius:18px;
    margin-bottom:25px;
">

<h1>🔎 Fake Product Review Detection</h1>

<p style="font-size:17px;">
AI Powered Review Analysis System
</p>

<p>
Detect suspicious product reviews using
Natural Language Processing and Machine Learning.
</p>

</div>
""", unsafe_allow_html=True)


# LOAD DATASET
@st.cache_data
def load_dataset():

    data = pd.read_csv("review_dataset.csv")

    data = data.dropna(subset=["review", "label"]).copy()

    data["review"] = data["review"].astype(str).str.strip()

    data["label"] = data["label"].astype(str).str.strip().str.lower()

    data = data[data["label"].isin(["fake", "genuine"])]

    return data[data["review"] != ""]


# TRAIN MODEL
@st.cache_resource
def train_model(csv_text):

    data = pd.read_csv(StringIO(csv_text))

    data = data.dropna(subset=["review", "label"]).copy()

    data["review"] = data["review"].astype(str).str.strip()

    data["label"] = data["label"].astype(str).str.strip().str.lower()

    data = data[
        data["label"].isin(["fake", "genuine"])
        & (data["review"] != "")
    ]

    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain fake and genuine labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["review"],
        data["label"],
        test_size=0.25,
        random_state=42,
        stratify=data["label"]
    )

    model = Pipeline([

        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )),

        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))

    ])

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    metrics = {

        "accuracy": accuracy_score(y_test, pred),

        "precision": precision_score(
            y_test, pred,
            pos_label="fake",
            zero_division=0
        ),

        "recall": recall_score(
            y_test, pred,
            pos_label="fake",
            zero_division=0
        ),

        "f1": f1_score(
            y_test, pred,
            pos_label="fake",
            zero_division=0
        ),

        "matrix": confusion_matrix(
            y_test, pred,
            labels=["genuine", "fake"]
        ),

        "report": classification_report(
            y_test, pred,
            zero_division=0
        )
    }

    return model, metrics, len(X_train), len(X_test)


# MODEL INITIALIZATION
try:

    data = load_dataset()

    if len(data) < 8 or data["label"].nunique() != 2:

        st.error("Dataset needs at least 8 records and both labels.")

        st.stop()

    model, metrics, train_count, test_count = train_model(
        data.to_csv(index=False)
    )

except Exception as error:

    st.error(f"Model Error: {error}")

    st.info(
        "Keep review_dataset.csv in the same folder as app.py."
    )

    st.stop()


# SIDEBAR
with st.sidebar:

    st.markdown("## 🔎 Review AI")

    st.caption("Smart Detection System")

    st.divider()

    st.markdown("### ⚙️ Model Information")

    st.write("**Algorithm**")

    st.info("Logistic Regression")

    st.write("**Feature Extraction**")

    st.info("TF-IDF Vectorization")

    st.metric("Training Records", train_count)

    st.metric("Testing Records", test_count)

    st.divider()

    st.markdown("### 📌 Features")

    st.markdown("""
    - 🔍 Fake Review Detection
    - 📊 Model Evaluation
    - 📁 CSV Analysis
    - 🤖 NLP Classification
    """)

    st.divider()

    st.caption("Built with Python & Machine Learning")


# MAIN TABS
tab1, tab2, tab3 = st.tabs([
    "📊 Model Performance",
    "🔍 Check a Review",
    "📁 Analyze CSV"
])


# TAB 1: MODEL PERFORMANCE
with tab1:

    st.subheader("📊 Model Evaluation Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.1%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['precision']:.1%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['recall']:.1%}"
    )

    c4.metric(
        "F1 Score",
        f"{metrics['f1']:.1%}"
    )

    st.divider()

    st.subheader("Confusion Matrix")

    cm = metrics["matrix"]

    fig, ax = plt.subplots()

    fig.patch.set_facecolor("#e9e9f5")

    ax.set_facecolor("#e9e9f5")

    ax.imshow(cm, cmap="Purples")

    ax.set_xticks([0, 1], labels=["Genuine", "Fake"])

    ax.set_yticks([0, 1], labels=["Genuine", "Fake"])

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("Actual Label")

    ax.set_title("Confusion Matrix")

    for i in range(2):

        for j in range(2):

            ax.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=15
            )

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Classification Report")

    st.code(metrics["report"])

    st.caption(
        "Metrics are calculated on the held-out demo dataset. "
        "They do not establish real-world model accuracy."
    )


# TAB 2: SINGLE REVIEW PREDICTION
with tab2:

    st.subheader("🔍 Check Product Review")

    st.write(
        "Enter a product review below to check whether "
        "it appears suspicious or genuine."
    )

    review = st.text_area(
        "Enter Review Text",
        placeholder="Type your product review here...",
        height=150
    )

    if st.button("🚀 Analyze Review", type="primary"):

        if len(review.strip()) < 5:

            st.warning("Please enter a longer review.")

        else:

            predicted = model.predict([review])[0]

            probs = model.predict_proba([review])[0]

            confidence = float(
                probs[list(model.classes_).index(predicted)]
            )

            if predicted == "fake":

                st.error("⚠️ Suspicious / Fake Review")

            else:

                st.success("✅ Likely Genuine Review")

            st.metric(
                "Model Confidence",
                f"{confidence:.1%}"
            )

            st.caption(
                "Confidence is an estimated model probability, "
                "not proof of review authenticity."
            )


# TAB 3: BULK CSV ANALYSIS
with tab3:

    st.subheader("📁 Bulk Review Analysis")

    st.write(
        "Upload a CSV file containing a column named review."
    )

    uploaded = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            batch = pd.read_csv(uploaded)

            if "review" not in batch.columns:

                st.error("CSV must contain a review column.")

            else:

                batch = batch.dropna(subset=["review"]).copy()

                batch["review"] = batch["review"].astype(str)

                batch["prediction"] = model.predict(
                    batch["review"]
                )

                probabilities = model.predict_proba(
                    batch["review"]
                )

                batch["fake_probability"] = probabilities[
                    :, list(model.classes_).index("fake")
                ]

                st.success("Analysis completed successfully!")

                st.dataframe(
                    batch,
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Results",
                    batch.to_csv(index=False).encode("utf-8"),
                    file_name="review_analysis_results.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(f"CSV Analysis Error: {error}")


# FOOTER
st.divider()

st.markdown("""
<div style="text-align:center; color:#c3c8ed; padding:15px;">

    <h4>🔎 Fake Review Detection System</h4>

    <p>Powered by Python | NLP | Scikit-learn | Streamlit</p>

</div>
""", unsafe_allow_html=True)
