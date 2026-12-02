# Quote Next-Word Predictor

An interactive Natural Language Processing (NLP) and Deep Learning web application that predicts and generates the next sequence of words from a user-provided starting phrase. Built using a Long Short-Term Memory (LSTM) neural network in TensorFlow/Keras and deployed with an interactive **Streamlit** user interface.

---

## Key Features

* **LSTM Sequential Text Generation:** Uses a trained LSTM neural network (`lstm_model.h5`) paired with a saved vocabulary tokenizer (`tokenizer.pkl`) and sequence padding configuration (`max_len.pkl`) to predict contextually relevant next words.
* **Interactive Streamlit Web App:** Clean, browser-based interface (`model.py`) allowing real-time text generation without touching code.
* **Customizable Output Length:** Adjust the number of words to generate (from **1 to 25 words**) using an interactive slider.
* **Temperature / Creativity Control:** Tune the sampling temperature from **0.00 (deterministic greedy argmax)** up to **1.50 (higher randomness and creative phrasing)** to control word diversity.

---

## Model Training & Hardware Note

> **Note on Training Epochs:** Due to hardware constraints (low laptop RAM) and the high computational time required for training deep sequential neural networks on CPU, this model was trained for **1 epoch**. Because of this single-epoch training setup, the app focuses on demonstrating the end-to-end NLP preprocessing, LSTM sequence modeling, temperature sampling, and Streamlit deployment pipeline rather than full linguistic convergence. Training for additional epochs on a GPU-enabled environment will significantly improve grammatical coherence and prediction accuracy.

---

## Repository Structure

```text
Quote-next-word-predictor/
├── lstm_model.h5        # Trained Keras LSTM model weights and architecture
├── tokenizer.pkl        # Fitted Keras Tokenizer mapping words to integer indices
├── max_len.pkl          # Maximum input sequence length used for padding
├── model.py             # Streamlit web application script for inference and UI
├── requirements.txt     # Python dependencies required to run the app
└── README.md            # Project documentation
