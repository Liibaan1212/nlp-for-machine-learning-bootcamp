# SMS Spam Detection Using Classical NLP

**Task:** Binary text classification  
**Language:** English  
**Dataset:** UCI SMS Spam Collection (5,574 labeled messages)

## Problem

This project classifies a short SMS message as `spam` (unwanted or deceptive) or `ham` (legitimate). The goal is to compare multiple classical NLP pipelines and select the strongest model for detecting the minority `spam` class.

## Dataset and license

- Source: [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- DOI: https://doi.org/10.24432/C5CC84
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Size: 5,574 English SMS messages
- Text column: `text`
- Target column: `label` (`ham` or `spam`)

The dataset is downloaded automatically on the first run. If automatic download is unavailable, download the official ZIP from the UCI page, extract `SMSSpamCollection`, and put that file in `data/`.

**Citation:** Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84.

## Repository structure

```text
sms-spam-nlp-final-project/
├── data/                 # UCI dataset snapshot (CC BY 4.0)
├── models/               # Saved winning pipeline
├── results/              # Metrics, errors and confusion matrix
├── src/
│   ├── data_processing.py
│   ├── train.py
│   └── predict.py
├── project_paper.md
├── requirements.txt
└── README.md
```

## Setup and run

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m src.data_processing
python -m src.train
python -m src.predict
```

## Cleaning and preprocessing

The pipeline reports missing text, duplicate text, label counts and message-length statistics. It strips whitespace, removes missing/empty messages, normalizes labels, keeps only `ham` and `spam`, and removes duplicate message bodies **before** the train/test split. A stratified 80/20 split is created with random state 42. Every vectorizer is fitted inside its model pipeline, so vocabulary and IDF statistics are learned from training data only.

The preprocessing experiment compares TF-IDF Logistic Regression with and without stopword removal. Negation terms (`no`, `not`, `nor`, `never`, and `n't`) are deliberately retained.

## Approaches compared

1. TF-IDF word unigrams + bigrams with Logistic Regression.
2. TF-IDF word unigrams + bigrams with Multinomial Naive Bayes.
3. Binary CountVectorizer unigrams + bigrams with Linear SVM.

All models use the same fixed stratified split. The training script writes a comparison table to `results/model_comparison.csv`.

## Model selection

The winner is selected by **highest spam-class F1** on the held-out test set. Spam is the minority class, and the project prioritizes balancing spam precision and spam recall rather than relying on accuracy alone. The winning fitted pipeline, including its vectorizer, is saved as `models/best_model.joblib`.

## Evaluation and error analysis

The script reports accuracy, spam precision, spam recall, spam F1 and macro F1 for every approach. It also writes a full classification report, confusion matrix, up to 50 best-model mistakes, and preprocessing comparison to `results/`. The paper includes five anonymized examples and discusses the observed error pattern.

The prediction script tests three new, manually written messages. Replace or add your own original messages before submission if desired.

## Results

Results below were measured with the fixed stratified split (random state 42) after cleaning and deduplication.

| Approach | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Count + Linear SVM | 0.9835 | 0.9912 | 0.8750 | 0.9295 | 0.9601 |
| TF-IDF + Logistic Regression | 0.9806 | 0.9030 | 0.9453 | 0.9237 | 0.9563 |
| TF-IDF + Multinomial Naive Bayes | 0.9758 | 0.9905 | 0.8125 | 0.8927 | 0.9395 |

The selected model is **Count + Linear SVM**, with spam F1 **0.9295**. Logistic Regression achieved higher spam recall (0.9453) but lower precision, while the Linear SVM gave the strongest overall spam F1. In the preprocessing comparison, removing stopwords reduced spam F1 from 0.9160 to 0.9077.

See the [model comparison](results/model_comparison.csv), [preprocessing comparison](results/preprocessing_comparison.csv), and [confusion matrix](results/confusion_matrix.png) for the generated evaluation artifacts.

## Limitations

The corpus contains English messages from particular collection sources and may not represent modern SMS, other languages, regional writing styles, or current scam tactics. A model can learn dataset-specific wording and may fail on obfuscated words, new fraud patterns, or messages whose meaning depends on context. The held-out test score is not a guarantee of real-world performance.

## License and attribution

Code in this repository may be released under the MIT License (add a LICENSE file if you choose). The dataset retains its CC BY 4.0 terms and must be attributed to Almeida and Hidalgo. Dataset licensing and code licensing are separate.
