
from pathlib import Path
import pandas as pd
import re
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay

# Dataset path
dataset_path = Path.home() / "Downloads" / "archive" / "phishing_email.csv"

print("Loading dataset...")
df = pd.read_csv(dataset_path, encoding="latin-1")

# Keep required columns and remove empty rows
df = df[["text_combined", "label"]].dropna()

X = df["text_combined"].astype(str)
y = df["label"].astype(int)

print("Dataset loaded:", len(df), "emails")
print("Label counts:")
print(y.value_counts())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build and train model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nTraining model...")
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save confusion matrix image
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Label 0", "Label 1"],
    cmap="Blues"
)

plt.title("Phishing Email Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Predict a sample email
print("\nEnter an email to check (type exit to stop):")

while True:
    email = input("\nEmail: ")

    if email.lower() == "exit":
        break

    result = int(model.predict([email])[0])

    if result == 1:
        print("Prediction: PHISHING")
    else:
        print("Prediction: SAFE")
