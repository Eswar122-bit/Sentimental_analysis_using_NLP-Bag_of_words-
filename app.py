"""
IMDB Sentiment Analyzer - Streamlit app
---------------------------------------
Loads `sentimental_analysis.pkl`, a joblib dict with:
    Model : RandomForestClassifier  (predicts 0 / 1)
    BOW   : CountVectorizer         (feature engineering, 5000 word-count features)
    LE    : LabelEncoder            (0 -> 'negative', 1 -> 'positive')

No scaler is stored in the pickle, so none is applied. The vectorizer was fitted
on raw review text (it lowercases and tokenizes by itself), so the review is passed
to it unchanged to match training.

Run:  streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "sentimental_analysis.pkl"

SAMPLES = {
    "Pick a sample...": "",
    "Glowing review": (
        "An absolute masterpiece. The acting was superb, the story gripped me "
        "from the first minute, and the soundtrack was beautiful. I loved every "
        "second of it and would happily watch it again."
    ),
    "Scathing review": (
        "What a waste of two hours. The plot made no sense, the dialogue was "
        "painfully bad and the acting was wooden. I wanted to walk out halfway "
        "through. Terrible film."
    ),
    "Mixed review": (
        "The visuals were great and a couple of performances stood out, but the "
        "second half dragged and the ending felt rushed and disappointing."
    ),
}

# --------------------------------------------------------------------------- #
# Custom CSS
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

/* page background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 55%, #24243e 100%);
}
.block-container { padding-top: 2rem; max-width: 880px; }

/* hero */
.hero {
    text-align: center;
    padding: 1.8rem 1rem 1.2rem 1rem;
    margin-bottom: 1rem;
}
.hero h1 {
    font-size: 2.6rem; font-weight: 700; margin-bottom: .2rem;
    background: linear-gradient(90deg, #f7971e, #ffd200);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #cfcfe8; font-size: 1.05rem; margin: 0; }

/* text area + inputs */
.stTextArea textarea {
    background: rgba(255,255,255,.07) !important;
    color: #fff !important;
    border: 1px solid rgba(255,255,255,.2) !important;
    border-radius: 14px !important;
    font-size: 1rem;
}
.stTextArea textarea:focus { border-color: #ffd200 !important; box-shadow: 0 0 0 2px rgba(255,210,0,.25) !important; }
label, .stMarkdown, .stCaption { color: #e6e6f5 !important; }

/* buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #f7971e, #ffd200);
    color: #1b1b2f; font-weight: 600; border: none;
    border-radius: 12px; padding: .65rem 1.6rem;
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 8px 20px rgba(247,151,30,.35); color: #1b1b2f;
}

/* result cards */
.result-card {
    border-radius: 20px; padding: 1.6rem; text-align: center; margin: 1.2rem 0;
    backdrop-filter: blur(10px); animation: pop .35s ease;
}
.result-card.pos { background: rgba(46,204,113,.14); border: 1px solid rgba(46,204,113,.55); }
.result-card.neg { background: rgba(231,76,60,.14);  border: 1px solid rgba(231,76,60,.55); }
.result-emoji { font-size: 3.4rem; line-height: 1; }
.result-label { font-size: 1.9rem; font-weight: 700; margin: .3rem 0 0 0; }
.result-card.pos .result-label { color: #2ecc71; }
.result-card.neg .result-label { color: #ff6b5b; }
.result-conf  { color: #dcdcf0; font-size: 1rem; }

@keyframes pop { from { opacity: 0; transform: scale(.96);} to { opacity: 1; transform: scale(1);} }

/* probability bars */
.pbar-wrap { margin: .6rem 0; }
.pbar-head { display: flex; justify-content: space-between; color: #e6e6f5; font-size: .92rem; margin-bottom: 4px; }
.pbar-bg { background: rgba(255,255,255,.12); border-radius: 10px; height: 14px; overflow: hidden; }
.pbar-fill { height: 100%; border-radius: 10px; }
.pbar-fill.pos { background: linear-gradient(90deg, #11998e, #38ef7d); }
.pbar-fill.neg { background: linear-gradient(90deg, #cb2d3e, #ef473a); }

/* word chips */
.chip {
    display: inline-block; padding: 4px 12px; margin: 3px; border-radius: 999px;
    font-size: .85rem; font-weight: 500; color: #fff;
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
}

/* metric tiles */
[data-testid="stMetric"] {
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.15);
    padding: 14px; border-radius: 14px;
}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: #fff !important; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,.07); border-radius: 10px 10px 0 0; padding: 8px 18px; color: #dcdcf0;
}
.stTabs [aria-selected="true"] { background: rgba(255,210,0,.18); color: #ffd200; }

/* sidebar */
section[data-testid="stSidebar"] { background: rgba(10,8,30,.85); }
section[data-testid="stSidebar"] * { color: #e6e6f5; }

footer, #MainMenu { visibility: hidden; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Model loading and prediction
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model... (first load can take a few seconds)")
def load_artifacts():
    bundle = joblib.load(MODEL_PATH)
    return bundle["Model"], bundle["BOW"], bundle["LE"]


def predict(texts, model, bow, le):
    """Return (labels, probabilities) for a list of reviews."""
    X = bow.transform(texts)                      # feature engineering
    proba = model.predict_proba(X)                # shape (n, 2), columns follow model.classes_
    pred_idx = model.classes_[np.argmax(proba, axis=1)]
    labels = le.inverse_transform(pred_idx.astype(int))
    return labels, proba


def influential_words(text, model, bow, le, top_n=8):
    """Words in the review that the Random Forest relies on most (global importance)."""
    vocab = bow.vocabulary_
    inv_vocab = np.array(sorted(vocab, key=vocab.get))
    X = bow.transform([text])
    idx = X.nonzero()[1]
    if idx.size == 0:
        return []
    imp = model.feature_importances_[idx]
    order = np.argsort(imp)[::-1][:top_n]
    return [(inv_vocab[idx[i]], float(imp[i])) for i in order]


def prob_bar(label, pct, kind):
    return (
        f'<div class="pbar-wrap"><div class="pbar-head"><span>{label}</span>'
        f"<span>{pct:.1f}%</span></div>"
        f'<div class="pbar-bg"><div class="pbar-fill {kind}" style="width:{pct:.1f}%"></div></div></div>'
    )


# --------------------------------------------------------------------------- #
# Load model (with friendly error)
# --------------------------------------------------------------------------- #
if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH.name}`. Place it in the same folder as app.py.")
    st.stop()

model, bow, le = load_artifacts()
class_names = list(le.classes_)  # ['negative', 'positive']

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🎬 About")
    st.write(
        "Classifies movie reviews as **positive** or **negative** using a "
        "Random Forest trained on bag-of-words features."
    )
    st.markdown("### Model pipeline")
    st.markdown(
        "1. **CountVectorizer** (5,000 words)\n"
        f"2. **RandomForest** ({model.n_estimators} trees)\n"
        "3. **LabelEncoder** to class name"
    )
    st.markdown("### Tips")
    st.caption(
        "Longer, opinionated reviews give more reliable results. The model only "
        "knows the 5,000 most frequent words from its training data, and it "
        "reads words, not sarcasm."
    )

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="hero"><h1>🎬 IMDB Sentiment Analyzer</h1>'
    "<p>Paste a movie review and find out how it feels.</p></div>",
    unsafe_allow_html=True,
)

tab_single, tab_batch = st.tabs(["✍️ Single review", "📂 Batch (CSV)"])

# --------------------------------------------------------------------------- #
# Tab 1: single review
# --------------------------------------------------------------------------- #
with tab_single:
    sample_choice = st.selectbox("Try a sample", list(SAMPLES.keys()), label_visibility="collapsed")
    if sample_choice != "Pick a sample...":
        st.session_state["review_text"] = SAMPLES[sample_choice]

    review = st.text_area(
        "Your review",
        key="review_text",
        height=190,
        placeholder="e.g. The cinematography was stunning and the performances felt genuine...",
    )

    analyze = st.button("Analyze sentiment", use_container_width=True)

    if analyze:
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            labels, proba = predict([review], model, bow, le)
            label = labels[0]
            p = dict(zip(le.inverse_transform(model.classes_.astype(int)), proba[0]))
            conf = p[label] * 100
            is_pos = label == "positive"

            st.markdown(
                f"""
                <div class="result-card {'pos' if is_pos else 'neg'}">
                    <div class="result-emoji">{'😍' if is_pos else '😡'}</div>
                    <div class="result-label">{label.upper()}</div>
                    <div class="result-conf">Confidence: {conf:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                prob_bar("Positive", p.get("positive", 0) * 100, "pos")
                + prob_bar("Negative", p.get("negative", 0) * 100, "neg"),
                unsafe_allow_html=True,
            )

            n_words = len(review.split())
            known = int(bow.transform([review]).nnz)
            c1, c2 = st.columns(2)
            c1.metric("Words in review", n_words)
            c2.metric("Words known to model", known)

            if known == 0:
                st.info("None of these words are in the model's vocabulary, so this prediction is unreliable.")
            elif known < 5:
                st.info("Very few recognised words, so treat this prediction with caution.")

            words = influential_words(review, model, bow, le)
            if words:
                st.markdown("**Most influential words in your review**")
                st.markdown(
                    "".join(f'<span class="chip">{w}</span>' for w, _ in words),
                    unsafe_allow_html=True,
                )
                st.caption("Ranked by the Random Forest's overall feature importance.")

# --------------------------------------------------------------------------- #
# Tab 2: batch CSV
# --------------------------------------------------------------------------- #
with tab_batch:
    st.write("Upload a CSV with a column of reviews to score them all at once.")
    file = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")

    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the CSV: {e}")
            st.stop()

        default_idx = list(df.columns).index("review") if "review" in df.columns else 0
        col = st.selectbox("Column containing the reviews", df.columns, index=default_idx)

        max_rows = st.slider(
            "Rows to score", 1, int(min(len(df), 20000)), int(min(len(df), 1000)),
            help="Scoring is fast, but very large files can use a lot of memory.",
        )

        if st.button("Run batch prediction", use_container_width=True):
            sub = df.head(max_rows).copy()
            texts = sub[col].fillna("").astype(str).tolist()
            with st.spinner("Scoring reviews..."):
                labels, proba = predict(texts, model, bow, le)

            sub["predicted_sentiment"] = labels
            sub["confidence_%"] = (proba.max(axis=1) * 100).round(1)

            pos = int((sub["predicted_sentiment"] == "positive").sum())
            neg = len(sub) - pos
            m1, m2, m3 = st.columns(3)
            m1.metric("Reviews scored", len(sub))
            m2.metric("Positive 😍", pos)
            m3.metric("Negative 😡", neg)

            # Accuracy if the file includes ground truth
            if "sentiment" in sub.columns:
                acc = (sub["sentiment"].astype(str).str.lower() == sub["predicted_sentiment"]).mean()
                st.success(f"Agreement with the file's `sentiment` column: **{acc * 100:.1f}%**")

            st.bar_chart(sub["predicted_sentiment"].value_counts())
            st.dataframe(sub, use_container_width=True, height=320)

            st.download_button(
                "⬇️ Download results (CSV)",
                sub.to_csv(index=False).encode("utf-8"),
                file_name="sentiment_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

st.markdown(
    "<p style='text-align:center;color:#8f8fb5;margin-top:2.5rem;font-size:.85rem'>"
    "Built with Streamlit · scikit-learn</p>",
    unsafe_allow_html=True,
)
