# Spam Filter

A machine-learning spam classifier built from raw email messages: custom
scikit-learn transformers, text normalization, and a comparison of three
classifiers reaching **98.5% cross-validated accuracy**.

The project follows the examples and techniques from *Hands-On Machine Learning
with Scikit-Learn, Keras & TensorFlow* by Aurélien Géron. The main
implementation is in [spam.ipynb](spam.ipynb).

## Results

Models were compared with 3-fold cross-validation on the training set
(2,500 ham and 500 spam messages before the train/test split):

| Model | CV accuracy |
| --- | --- |
| Logistic Regression | **0.9850** |
| Multinomial Naive Bayes | 0.9846 |
| Linear SVC | 0.9842 |

The notebook finishes by evaluating the best model (Logistic Regression) on
the held-out test set with precision and recall — precision matters most for
spam filtering, because marking a legitimate email as spam is worse than
letting one spam message through.

## Approach

1. **Parse** raw email files, including MIME headers and multipart messages.
2. **Extract** readable content from plain-text and HTML emails.
3. **Normalize** text by lowercasing, replacing URLs and numbers, removing
   punctuation, and applying Porter stemming.
4. **Vectorize** with two custom scikit-learn transformers
   (`EmailToWordCounterTransformer` and `WordCounterToVectorTransformer`)
   that turn each email into word-count features over a learned vocabulary.
5. **Classify** and compare Logistic Regression, Multinomial Naive Bayes,
   and Linear SVC.

## Dataset

The project uses the [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/),
which contains legitimate (`ham`) and spam email messages. The notebook
downloads the `easy_ham` and `spam` archives into `datasets/` if those folders
do not already exist. The email corpus is stored locally and is not tracked
by Git.

## Setup and usage

Create or activate a Python environment, then install the notebook
dependencies:

```bash
python -m pip install -r requirements.txt
```

Open and run [spam.ipynb](spam.ipynb) from this directory. The first dataset
download requires an internet connection; later runs reuse the extracted files.

## What I learned

- Real-world email is messy: MIME structures, HTML bodies, and encodings all
  need handling before any machine learning happens.
- Writing custom scikit-learn transformers makes the whole preprocessing
  chain composable and reusable inside a `Pipeline`.
- Simple bag-of-words models already work very well for spam; the remaining
  errors are more about ambiguous messages than model capacity.

## Project structure

```text
Spam-filter/
├── datasets/        # Local SpamAssassin data (not tracked by Git)
├── spam.ipynb       # Main data preparation and classification notebook
├── README.md        # Project documentation
├── requirements.txt # Python dependencies
├── LICENSE
└── .gitignore
```
