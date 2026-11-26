from pathlib import Path
import pandas as pd

file = Path.home() / "Downloads" / "archive" / "phishing_email.csv"

counts = {}
examples = {}

for chunk in pd.read_csv(
    file,
    chunksize=50000,
    encoding="latin-1"
):
    labels = chunk["label"].value_counts()

    for label, count in labels.items():
        counts[label] = counts.get(label, 0) + count

    for label in chunk["label"].unique():
        if label not in examples:
            text = chunk.loc[
                chunk["label"] == label, "text_combined"
            ].iloc[0]
            examples[label] = str(text)[:300]

print("Full dataset label counts:")
print(counts)

print("\nSample email for each label:")
for label, email in examples.items():
    print("\nLabel:", label)
    print(email)