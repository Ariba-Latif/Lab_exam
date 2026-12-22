from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "emotion_dataset_v5_clean.csv"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

def main():
    if not DATA.exists():
        raise SystemExit("Dataset not found. Run: python download_data.py")

    df = pd.read_csv(DATA)
    if not {"sentence", "emotion"}.issubset(df.columns):
        raise SystemExit(f"Expected sentence/emotion columns; found {list(df.columns)}")

    df = df[["sentence", "emotion"]].dropna()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["emotion"] = df["emotion"].astype(str).str.strip()
    df = df[(df["sentence"] != "") & (df["emotion"] != "")]
    df = df.drop_duplicates(subset=["sentence", "emotion"])

    print("Dataset shape after cleaning:", df.shape)
    print("Number of emotion classes:", df["emotion"].nunique())
    print(df["emotion"].value_counts())

    # Demonstrate explicit preprocessing. TF-IDF also receives the cleaned text.
    df["clean_text"] = df["sentence"].apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""]

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["emotion"],
        test_size=0.20, random_state=42, stratify=df["emotion"]
    )

    # BoW and TF-IDF practical representations
    bow = CountVectorizer(max_features=5000)
    bow_matrix = bow.fit_transform(X_train)
    print("\nBoW matrix shape:", bow_matrix.shape)

    tfidf_demo = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_matrix = tfidf_demo.fit_transform(X_train)
    print("TF-IDF matrix shape:", tfidf_matrix.shape)

    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
    }

    results = []
    best_name, best_f1, best_pipeline = None, -1, None
    best_predictions = None

    for name, classifier in candidates.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                                      sublinear_tf=True)),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="weighted", zero_division=0
        )
        results.append({
            "model": name, "accuracy": accuracy,
            "weighted_precision": precision, "weighted_recall": recall,
            "weighted_f1": f1
        })
        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} "
              f"| Recall: {recall:.4f} | F1: {f1:.4f}")
        print(classification_report(y_test, predictions, zero_division=0))

        if f1 > best_f1:
            best_name, best_f1, best_pipeline = name, f1, pipeline
            best_predictions = predictions

    results_df = pd.DataFrame(results).sort_values("weighted_f1", ascending=False)
    results_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    joblib.dump(best_pipeline, MODEL_DIR / "best_emotion_model.joblib")
    (MODEL_DIR / "model_info.json").write_text(
        json.dumps({"best_model": best_name, "classes": sorted(df["emotion"].unique())},
                   indent=2),
        encoding="utf-8"
    )

    labels = sorted(df["emotion"].unique())
    cm = confusion_matrix(y_test, best_predictions, labels=labels)
    plt.figure(figsize=(14, 11))
    sns.heatmap(cm, cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.xticks(rotation=70, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    report = classification_report(y_test, best_predictions, output_dict=True,
                                   zero_division=0)
    pd.DataFrame(report).transpose().to_csv(OUT_DIR / "classification_report.csv")
    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print("Saved model to models/best_emotion_model.joblib")
    print("Saved evaluation outputs in outputs/")

if __name__ == "__main__":
    main()
