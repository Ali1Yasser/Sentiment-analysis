# COVID-19 Tweet Sentiment Analysis

Sentiment classification of COVID-19 tweets into **Negative**, **Neutral** and **Positive**, comparing three models:

- **Simple RNN** (baseline)
- **Bidirectional LSTM**
- **DistilBERT** (fine-tuned transformer)

All three are deployed in a **Streamlit** web app where you can type any text, pick a model and see the prediction with its confidence and class probabilities.

![Streamlit app](results/hard_test.png)

## Results

All models were evaluated on the same stratified test set (8,225 tweets, 20% of the data).

| Model          | Accuracy   | Precision  | Recall     | F1-score   |
| -------------- | ---------- | ---------- | ---------- | ---------- |
| Simple RNN     | 76.92%     | 76.98%     | 76.92%     | 76.94%     |
| BiLSTM         | 83.29%     | 83.63%     | 83.29%     | 83.02%     |
| **DistilBERT** | **91.66%** | **91.71%** | **91.66%** | **91.61%** |

_Precision, recall and F1 are weighted averages over the three classes._

DistilBERT wins clearly thanks to pre-training and self-attention, which let it understand context instead of reacting to individual words. Neutral was the hardest class for every model (it's only 18.7% of the data, and many neutral tweets are news headlines full of emotional words). The full analysis, plots and confusion matrices are in the notebook.

## Dataset

[COVID-19 NLP Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (`Corona_NLP_train.csv`, 41,157 tweets). The original five classes were merged into three: Extremely Negative + Negative → Negative, Neutral, Positive + Extremely Positive → Positive.

## Project structure

```
├── sentiment-analysis_final.ipynb   # full pipeline: EDA, preprocessing, training, evaluation, saving
├── app.py                           # Streamlit app
├── preprocessing.py                 # text cleaning shared by the notebook and the app
├── requirements.txt
├── saved_models/
│   ├── rnn_model.keras
│   ├── lstm_model.keras
│   ├── keras_tokenizer.pkl
│   ├── label_encoder.pkl
│   ├── sequence_config.json
│   └── bert_sentiment_model/        # download separately, see below
└── results/                         # confusion matrices, comparison table, app screenshots
```

## Prediction pipelines

| Model               | Pipeline                                                 |
| ------------------- | -------------------------------------------------------- |
| Simple RNN / BiLSTM | text → full cleaning → Keras tokenizer → padding → model |
| DistilBERT          | text → light cleaning → DistilBERT tokenizer → model     |

TF-IDF is not used for any of these models: the RNN and LSTM need word order, and DistilBERT needs its own tokenizer's output.

## Running the app

**1. Download the DistilBERT model.** It's about 268 MB, too large for GitHub:

> **https://drive.google.com/file/d/1CDvAy8h6hipqXcLJslOw4secB3Ihnnk0/view?usp=sharing**

Unzip it so the files end up in `saved_models/bert_sentiment_model/` (that folder should directly contain `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`).

**2. Create a virtual environment with Python 3.12 and install the requirements:**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

**3. Start the app:**

```bash
streamlit run app.py
```

The first run downloads a few small NLTK word lists, so an internet connection is needed.

## Notes

- Training was done on Kaggle with a T4 GPU. DistilBERT was trained in a fresh kernel session after the Keras models, because TensorFlow and PyTorch conflict on the GPU in the same session (details in the notebook).
- The notebook already contains all outputs. Re-running it retrains the models, so the numbers will shift slightly.
