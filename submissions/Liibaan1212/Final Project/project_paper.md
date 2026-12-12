# SMS Spam Detection Using Classical NLP

**Student:** [Your full name exactly as it should appear on the Somast certificate]  
**Course / Bootcamp:** [Course name]  
**Date:** [Submission date]

> Complete every bracketed field after running the experiment. Do not report guessed metrics or describe errors you have not inspected.

## 1. Problem Statement and Motivation

Short Message Service (SMS) remains a channel for ordinary communication and unwanted promotional or fraudulent messages. This project develops a binary text-classification system that labels a message as `ham` (legitimate) or `spam` (unwanted). A spam filter can help users prioritize messages and avoid suspicious content.

The project compares three classical machine-learning approaches using the same train/test split. The primary selection criterion is spam-class F1 because the spam class is the minority class and both false alarms and missed spam matter.

## 2. Dataset and Preprocessing

The dataset is the SMS Spam Collection from the UCI Machine Learning Repository. It contains 5,574 English SMS messages and is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). The original dataset citation is: Almeida, T. & Hidalgo, J. (2011), *SMS Spam Collection*, UCI Machine Learning Repository, https://doi.org/10.24432/C5CC84.

The text field is `text`; the target is `label`, with values `ham` and `spam`.

**Exploration results:**
- Raw documents: 5,574
- Missing text: 0
- Duplicate texts: 403
- Documents after cleaning and deduplication: 5,160
- Final ham count: 4,518
- Final spam count: 642
- Typical document length: median 61 characters; the middle 50% spans 36–118 characters (mean 79.14).

Cleaning is implemented in `src/data_processing.py`. It strips surrounding whitespace, removes missing or empty text, normalizes labels, excludes unexpected labels, and removes duplicate message bodies before splitting. A stratified 80/20 train/test split with random state 42 is used. Vectorizers are part of scikit-learn Pipelines and are fitted only on training data, avoiding test-data vocabulary leakage.

The preprocessing comparison uses TF-IDF Logistic Regression with and without stopword removal. Common negation terms are retained so that phrases such as “not good” are not reduced to a misleading positive-looking representation.

## 3. Approaches

**Approach 1 — TF-IDF + Logistic Regression.** TF-IDF represents each message using weighted word and n-gram features. Logistic Regression learns a linear decision boundary and supports class weighting to account for imbalance.

**Approach 2 — TF-IDF + Multinomial Naive Bayes.** This probabilistic classifier estimates class probabilities from feature frequencies. It is a common and efficient baseline for sparse text features.

**Approach 3 — Binary CountVectorizer + Linear SVM.** Binary counts represent whether a token or n-gram appears, rather than its frequency. Linear SVM learns a maximum-margin boundary and is effective with sparse, high-dimensional text features.

All three approaches use the same training and test partitions. Hyperparameters are fixed in advance in the training script; the test set is used for final comparison, not tuning.

## 4. Results and Discussion

| Approach | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9806 | 0.9030 | 0.9453 | 0.9237 | 0.9563 |
| TF-IDF + Multinomial Naive Bayes | 0.9758 | 0.9905 | 0.8125 | 0.8927 | 0.9395 |
| Binary Count + Linear SVM | 0.9835 | 0.9912 | 0.8750 | 0.9295 | 0.9601 |

The selection rule is the highest spam-class F1 on the held-out test set. The winning approach was **Binary Count + Linear SVM**, with spam F1 of **0.9295**. This criterion is appropriate because accuracy can conceal weak minority-class detection; spam F1 balances precision and recall.

**Preprocessing comparison:**

| Preprocessing | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| No stopword removal | 0.9787 | 0.8955 | 0.9375 | 0.9160 |
| Stopword removal (negations retained) | 0.9767 | 0.8939 | 0.9219 | 0.9077 |

Stopword removal reduced spam F1 by about 0.0083 on this split. Removing common words may discard useful context or phrase patterns even when negations are retained.

![Confusion matrix for the selected Count + Linear SVM model](results/confusion_matrix.png)

## 5. Error Analysis and Examples

The following are shortened summaries of examples in `results/best_model_errors.csv`; phone numbers and explicit details are omitted.

| Message (shortened/anonymized) | True label | Predicted label | Possible reason |
|---|---|---|---|
| Free game offer from a mobile games service; reply with a keyword to activate | spam | ham | Promotional language is mixed with service-specific terms and abbreviations. |
| “Sorry I missed your call … let’s talk when you have the time” (number omitted) | spam | ham | Conversational wording resembles ordinary personal messages. |
| Notice about a paid video clip purchase and an invitation to send another clip | spam | ham | Transactional phrasing makes the unsolicited paid service less obvious. |
| Mobile offer package notice with an unsubscribe delay and abbreviated reply instructions | spam | ham | Unusual abbreviations and brand-specific vocabulary are sparse in training data. |
| Adult-service invitation with text-to-join instructions (explicit details omitted) | spam | ham | Informal first-person wording lacks some of the common promotional patterns. |

**Observed pattern:** Most listed mistakes are spam messages predicted as ham. Several are written like conversational or transactional service notices and use domain-specific wording, abbreviations, and codes rather than obvious prize or marketing language. The error file also contains a ham message warning about passwords and PINs that was predicted as spam, likely because its security vocabulary overlaps with suspicious-message features.

**Sanity checks:** `python -m src.predict` ran the saved best model on these manually written messages:
1. “Hi, are we still meeting for lunch tomorrow?” — ham
2. “URGENT! You have won a cash prize. Call now to claim your reward!” — spam
3. “Please send me the notes from today's lecture when you have time.” — ham

## 6. Limitations and Lessons Learned

The dataset is English-only and reflects particular sources and collection periods. It may not represent current scam campaigns, other languages, local slang, code-switching, or messages containing obfuscated links and spelling. A held-out test split measures performance on this dataset distribution, not guaranteed performance on future real-world messages.

The project demonstrates the importance of removing duplicates before splitting, fitting vectorizers only on training data, comparing models on identical data partitions, and selecting metrics that reflect class imbalance. Future work could evaluate on a newer independent dataset, test robustness to spelling obfuscation, and explore character n-grams or pretrained language models.

## Reproducibility

```bash
pip install -r requirements.txt
python -m src.data_processing
python -m src.train
python -m src.predict
```
