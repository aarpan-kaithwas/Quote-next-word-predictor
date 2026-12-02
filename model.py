from pathlib import Path
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Next-Word Predictor", page_icon="✍️")
st.title("Quote Next-Word Predictor")
st.write("Enter a starting phrase and generate the next words using your trained model.")


@st.cache_resource
def load_artifacts():
    model = load_model(BASE_DIR / "lstm_model.h5")

    with open(BASE_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    # Match the exact sequence length your trained model expects
    max_len = model.input_shape[1] or 20
    try:
        with open(BASE_DIR / "max_len.pkl", "rb") as f:
            saved_max_len = pickle.load(f)
            if isinstance(saved_max_len, (int, np.integer)):
                max_len = int(saved_max_len)
            elif isinstance(saved_max_len, dict) and "max_len" in saved_max_len:
                max_len = int(saved_max_len["max_len"])
    except FileNotFoundError:
        pass

    index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}
    return model, tokenizer, index_to_word, max_len


model, tokenizer, index_to_word, max_len = load_artifacts()


def sample_next_word(text: str, temperature: float = 0.0) -> str:
    cleaned = text.lower().strip()
    if not cleaned:
        return ""

    seq = tokenizer.texts_to_sequences([cleaned])[0]
    if not seq:
        return ""

    padded = pad_sequences([seq], maxlen=max_len, padding="pre")
    probs = model.predict(padded, verbose=0)[0]

    # Avoid predicting index 0 (padding token)
    probs = probs.copy()
    probs[0] = 0.0

    if probs.sum() == 0:
        return ""

    if temperature <= 0:
        pred_index = int(np.argmax(probs))
    else:
        scaled = np.log(np.maximum(probs, 1e-12)) / temperature
        exp_preds = np.exp(scaled - np.max(scaled))
        sampling_probs = exp_preds / np.sum(exp_preds)
        pred_index = int(np.random.choice(len(sampling_probs), p=sampling_probs))

    return index_to_word.get(pred_index, "")


def generate_sequence(seed_text: str, num_words: int, temperature: float) -> str:
    output = seed_text.strip()
    for _ in range(num_words):
        nxt = sample_next_word(output, temperature=temperature)
        if not nxt:
            break
        output += " " + nxt
    return output


seed_text = st.text_input("Seed phrase", value="the meaning of life")

col1, col2 = st.columns(2)
with col1:
    num_words = st.slider("Words to generate", min_value=1, max_value=25, value=10)
with col2:
    temperature = st.slider(
        "Creativity (0 = greedy argmax)",
        min_value=0.0,
        max_value=1.5,
        value=0.0,
        step=0.1,
    )

if st.button("Generate"):
    if not seed_text.strip():
        st.warning("Please enter a seed phrase first.")
    else:
        result = generate_sequence(seed_text, num_words=num_words, temperature=temperature)
        st.subheader("Generated Output")
        st.write(result)