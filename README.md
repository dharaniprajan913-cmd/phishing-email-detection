
# Phishing Email Detection Model

## About
A machine learning project that classifies email text as Safe or Phishing using Scikit-learn.

## Dataset
Dataset used: Phishing Email Dataset from Kaggle.
The dataset is not included in this repository because of its large size.

Dataset columns used:
- text_combined
- label

## Technologies
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Model
TF-IDF Vectorizer with Logistic Regression.

## Results
- Dataset size: 82,486 emails
- Test samples: 16,498
- Accuracy: 98.62%

## How to Run
Install required libraries:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python phishing_detector.py
```

## Output
- Classification report
- Confusion matrix
- Email prediction (Safe / Phishing)
