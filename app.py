import streamlit as st
import torch
import re
from transformers import BertTokenizerFast
from model import BERT_BiLSTM

# =========================
# CONFIG
# =========================
MODEL_PATH = "bert_bilstm_sentiment_model.pth"
MAX_LEN = 64

LABELS = ["Negative", "Neutral", "Positive"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# TEXT PREPROCESSING
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# =========================
# LOAD MODEL & TOKENIZER
# =========================
@st.cache_resource
def load_model():
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    model = BERT_BiLSTM()
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    model.to(device)
    model.eval()

    return tokenizer, model

tokenizer, model = load_model()

# =========================
# PREDICTION FUNCTION
# =========================
def predict_sentiment(text):
    text = clean_text(text)

    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    return LABELS[pred], probs.squeeze().cpu().numpy()

# =========================
# SESSION STATE
# =========================
if "history" not in st.session_state:
    st.session_state.history = []

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Sentiment Intelligence",
    page_icon="🧠",
    layout="wide"
)

# =========================
# GLOBAL STYLES
# =========================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #fdfcfb, #e2ebf0);
}
.main-title {
    font-size: 48px;
    font-weight: 900;
}
.sub-title {
    color: #6b7280;
    font-size: 18px;
}
.card {
    background: rgba(255,255,255,0.9);
    padding: 30px;
    border-radius: 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.08);
}
.center {
    text-align: center;
}
.emoji-big {
    font-size: 64px;
}
.history-item {
    padding: 15px;
    border-bottom: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# =========================
# SIDEBAR MENU
# =========================
st.sidebar.markdown("## 🧭 Navigation")
menu = st.sidebar.radio(
    "",
    ["🧪 Analyze Comment", "🕘 Session History"]
)

st.sidebar.markdown("---")


# =========================
# HEADER
# =========================
st.markdown("""
<div class="center">
    <div class="main-title">🧠 Sentiment Intelligence</div>
    <div class="sub-title">
        Understand emotions in text with deep learning & emojis 😍😐😡
    </div>
</div>
""", unsafe_allow_html=True)

st.write("")

# =========================
# ANALYZE PAGE
# =========================
if menu == "🧪 Analyze Comment":

    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("💬 Enter Text")

        user_text = st.text_area(
            "",
            height=220,
            placeholder="✍️ Example: The product arrived on time and works as expected."
        )

        analyze = st.button("🚀 Analyze Sentiment", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card center">', unsafe_allow_html=True)
        st.subheader("📊 Result")

        if analyze and user_text.strip():
            sentiment, probs = predict_sentiment(user_text)
            confidence = float(max(probs) * 100)

            if sentiment == "Positive":
                emoji = "😍😊😁"
            elif sentiment == "Neutral":
                emoji = "😐🙂🤔"
            else:
                emoji = "😡😠💔"

            mood_emoji = "🌟" if confidence > 90 else "✨" if confidence > 70 else "🔍"

            st.markdown(f"<div class='emoji-big'>{emoji}</div>", unsafe_allow_html=True)
            st.markdown(f"### {sentiment} {mood_emoji}")
            st.metric("Confidence", f"{confidence:.2f}%")

            # Save history
            st.session_state.history.insert(
                0,
                {
                    "text": user_text,
                    "sentiment": sentiment,
                    "confidence": confidence
                }
            )

            st.write("### 📈 Confidence Breakdown")
            for label, score in zip(LABELS, probs):
                bar_emoji = "💚" if label == "Positive" else "💛" if label == "Neutral" else "❤️"
                st.write(f"{bar_emoji} **{label}**")
                st.progress(float(score))

        else:
            st.info("🕐 Waiting for text input...")

        st.markdown('</div>', unsafe_allow_html=True)

# =========================
# HISTORY PAGE
# =========================
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🕘 Session History")

    if st.session_state.history:
        if st.button("🗑 Clear History"):
            st.session_state.history = []

        for item in st.session_state.history:
            emoji = "😍" if item["sentiment"] == "Positive" else "😐" if item["sentiment"] == "Neutral" else "😡"
            st.markdown(
                f"""
                <div class="history-item">
                    <b>{emoji} {item["sentiment"]}</b> — {item["confidence"]:.2f}%<br>
                    <span style="color:#6b7280;">{item["text"]}</span>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("📭 No history yet. Analyze some text!")

    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.write("")
st.markdown(
    "<center style='color:#9ca3af;'>✨ ✨</center>",
    unsafe_allow_html=True
)
