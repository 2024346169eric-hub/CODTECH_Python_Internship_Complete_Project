"""
Task 4: Machine Learning Model Implementation

This script builds a spam detection model using:
- pandas
- scikit-learn
- TF-IDF vectorizer
- Multinomial Naive Bayes

Deliverable:
- Python script
- Trained model
- Evaluation output
"""

import os
import zipfile
import requests
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def load_spam_dataset():
    """
    Loads UCI SMS Spam Collection dataset.
    Uses fallback sample data if download fails.
    """
    dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = os.path.join(OUTPUT_DIR, "smsspamcollection.zip")
    extract_dir = os.path.join(OUTPUT_DIR, "sms_spam_collection")

    try:
        response = requests.get(dataset_url, timeout=30)
        response.raise_for_status()

        with open(zip_path, "wb") as file:
            file.write(response.content)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        file_path = os.path.join(extract_dir, "SMSSpamCollection")
        df = pd.read_csv(file_path, sep="\\t", names=["label", "message"])
        print("Loaded UCI SMS Spam Collection dataset.")
        return df

    except Exception as error:
        print("Dataset download failed. Using fallback sample dataset.")
        print("Reason:", error)

        fallback_data = [
            ("ham", "Hi Eric, are we meeting for the project discussion today?"),
            ("ham", "Please submit the assignment before the deadline."),
            ("ham", "Can you send me the Python code for review?"),
            ("ham", "Your class starts at 10 AM tomorrow."),
            ("ham", "Let us prepare the internship report together."),
            ("ham", "I will call you after the lecture."),
            ("ham", "The meeting has been rescheduled to Monday."),
            ("ham", "Please check your email for the project document."),
            ("spam", "Congratulations! You have won a free iPhone. Claim now!"),
            ("spam", "URGENT! Your account has been selected for a cash prize."),
            ("spam", "Win money instantly by clicking this link."),
            ("spam", "You have won a lottery worth $5000. Reply WIN."),
            ("spam", "Get cheap loans approved immediately. Apply now."),
            ("spam", "Free entry in contest. Text YES to claim reward."),
            ("spam", "Limited offer! Buy now and get 90 percent discount."),
            ("spam", "Your number has been chosen for a special reward."),
        ]
        return pd.DataFrame(fallback_data, columns=["label", "message"])

def train_spam_model(df):
    """
    Trains and evaluates the spam detection model.
    """
    X = df["message"]
    y = df["label"]

    stratify_value = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=stratify_value
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("Model Accuracy:", round(accuracy * 100, 2), "%")
    print(report)

    report_path = os.path.join(OUTPUT_DIR, "task4_model_evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Task 4: Spam Detection Model Evaluation\\n")
        file.write("=" * 45 + "\\n")
        file.write(f"Accuracy: {round(accuracy * 100, 2)}%\\n\\n")
        file.write(report)

    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(values_format="d", ax=ax)
    plt.title("Spam Detection Confusion Matrix")

    cm_path = os.path.join(OUTPUT_DIR, "task4_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.show()

    model_path = os.path.join(MODEL_DIR, "task4_spam_detection_model.joblib")
    joblib.dump(model, model_path)

    return model, model_path, report_path, cm_path

if __name__ == "__main__":
    spam_df = load_spam_dataset()

    csv_path = os.path.join(OUTPUT_DIR, "task4_spam_dataset.csv")
    spam_df.to_csv(csv_path, index=False)

    model, model_path, report_path, cm_path = train_spam_model(spam_df)

    test_messages = [
        "Congratulations, you won a free prize. Claim now!",
        "Please complete your internship task and submit the report.",
        "Urgent offer! Click the link to win cash."
    ]

    print("\\nCustom Predictions:")
    for message in test_messages:
        prediction = model.predict([message])[0]
        print(f"Message: {message}")
        print(f"Prediction: {prediction}")
        print("-" * 50)

    print("Task 4 completed successfully.")
    print("Dataset saved at:", csv_path)
    print("Model saved at:", model_path)
    print("Report saved at:", report_path)
    print("Confusion matrix saved at:", cm_path)
