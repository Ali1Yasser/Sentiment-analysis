"""
COVID-19 Tweet Sentiment Analyzer - Streamlit app

Run with:  streamlit run app.py

Prediction pipelines (no TF-IDF anywhere):
  LSTM / RNN : text -> clean_text() -> Keras tokenizer -> padding -> Keras model
  DistilBERT : text -> light_clean() -> BERT tokenizer -> transformer model
"""
import os
import json
import pickle
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # hide TensorFlow startup logs
os.environ["USE_TF"] = "0"                 # transformers should use PyTorch only

# torch is imported before TensorFlow on purpose: on Windows, loading them
# in the opposite order can fail with a DLL error.
import torch
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from preprocessing import clean_text, light_clean

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "saved_models"
BERT_DIR = SAVE_DIR / "bert_sentiment_model"

MODELS = {
    "BiLSTM": ("keras", "lstm_model.keras"),
    "Simple RNN (baseline)": ("keras", "rnn_model.keras"),
    "DistilBERT": ("bert", None),
}
EMOJI = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}


# ----------------------------------------------------------------------------
# Loading (cached, so every model is loaded only once per session)
# ----------------------------------------------------------------------------
class CompatTokenizer:
    """Stand-in for the Keras Tokenizer when unpickling.

    Newer Keras versions removed the Tokenizer class, so the pickle may point
    to a module that isn't installed. This class rebuilds the saved tokenizer
    from its stored vocabulary and repeats Keras' texts_to_sequences logic
    exactly, so the word IDs are the same as during training.
    """

    def texts_to_sequences(self, texts):
        oov_index = self.word_index.get(self.oov_token) if self.oov_token else None
        sequences = []
        for text in texts:
            if self.lower:
                text = text.lower()
            for ch in self.filters:
                text = text.replace(ch, self.split)
            seq = []
            for word in (w for w in text.split(self.split) if w):
                idx = self.word_index.get(word)
                if idx is not None and not (self.num_words and idx >= self.num_words):
                    seq.append(idx)
                elif oov_index is not None:
                    seq.append(oov_index)
            sequences.append(seq)
        return sequences


class _TokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Tokenizer":
            return CompatTokenizer
        return super().find_class(module, name)


@st.cache_resource(show_spinner=False)
def load_keras_assets():
    with open(SAVE_DIR / "keras_tokenizer.pkl", "rb") as f:
        tokenizer = _TokenizerUnpickler(f).load()
    with open(SAVE_DIR / "sequence_config.json") as f:
        config = json.load(f)
    with open(SAVE_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    class_names = [str(c) for c in label_encoder.classes_]
    return tokenizer, config, class_names


@st.cache_resource(show_spinner=False)
def load_keras_model(filename):
    import tensorflow as tf
    return tf.keras.models.load_model(SAVE_DIR / filename)


@st.cache_resource(show_spinner=False)
def load_bert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    return tokenizer, model


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def predict_keras(text, model_file):
    from tensorflow.keras.utils import pad_sequences

    tokenizer, config, class_names = load_keras_assets()
    model = load_keras_model(model_file)

    cleaned = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=config["max_len"],
                           padding=config["padding"], truncating=config["truncating"])
    probs = model.predict(padded, verbose=0)[0]
    return class_names, probs, cleaned


def predict_bert(text):
    tokenizer, model = load_bert()
    cleaned = light_clean(text)
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].numpy()
    class_names = [model.config.id2label[i] for i in range(len(probs))]
    return class_names, probs, cleaned


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="💬", layout="centered")

st.title("💬 COVID-19 Tweet Sentiment Analyzer")
st.caption("Classify a tweet as Negative, Neutral or Positive with an LSTM, a Simple RNN or a fine-tuned DistilBERT.")

if not SAVE_DIR.exists():
    st.error("The `saved_models` folder wasn't found next to `app.py`. "
             "Unzip `sentiment_project.zip` into this folder and restart the app.")
    st.stop()

text = st.text_area(
    "Tweet or any text",
    height=130,
    placeholder="e.g. Supermarket shelves are empty again, I can't find any toilet paper!",
)
model_name = st.selectbox("Model", list(MODELS.keys()), index=2)
predict = st.button("Predict", type="primary")

if predict:
    if not text.strip():
        st.warning("Type some text first.")
        st.stop()

    kind, model_file = MODELS[model_name]
    with st.spinner(f"Running {model_name}... (the first prediction also loads the model)"):
        if kind == "keras":
            class_names, probs, processed = predict_keras(text, model_file)
        else:
            class_names, probs, processed = predict_bert(text)

    best = int(np.argmax(probs))
    label = class_names[best]

    st.divider()
    col1, col2 = st.columns(2)
    col1.metric("Predicted sentiment", f"{EMOJI.get(label, '')} {label}")
    col2.metric("Confidence", f"{probs[best]:.1%}")

    st.subheader("Class probabilities")
    prob_df = pd.DataFrame({"Sentiment": class_names, "Probability": probs.astype(float)})
    chart = (
        alt.Chart(prob_df)
        .mark_bar()
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Sentiment:N", sort=class_names, title=None),
            tooltip=["Sentiment", alt.Tooltip("Probability:Q", format=".2%")],
        )
        .properties(height=140)
    )
    st.altair_chart(chart)
    st.dataframe(
        prob_df.style.format({"Probability": "{:.2%}"}),
        hide_index=True,
    )

    with st.expander("What the model actually received"):
        if kind == "keras":
            st.write("Cleaned text (lowercased, no stopwords, lemmatized), then turned into word IDs and padded:")
            if not processed:
                st.info("Nothing was left after cleaning, so this prediction is basically a guess.")
        else:
            st.write("Lightly cleaned text, passed straight to the DistilBERT tokenizer:")
        st.code(processed or "(empty)", language=None)

st.divider()
st.caption("No TF-IDF is used: the LSTM/RNN read padded word-ID sequences, "
           "and DistilBERT reads its own tokenizer's output.")
