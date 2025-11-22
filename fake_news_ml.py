import re
import string
import joblib
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    model: Any


@dataclass
class FakeNewsDetector:
    csv_path: str
    text_column: str = "text"
    label_column: str = "label"
    test_size: float = 0.2
    random_state: int = 42
    max_features: int = 5000

    vectorizer: TfidfVectorizer = field(init=False)
    X_train: Any = field(init=False)
    X_test: Any = field(init=False)
    y_train: Any = field(init=False)
    y_test: Any = field(init=False)
    trained_models: List[ModelResult] = field(default_factory=list, init=False)

    def __post_init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            max_features=self.max_features
        )

    # ------------ Text Preprocessing ------------ #

    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning:
        - Lowercase
        - Remove URLs, HTML tags, digits, punctuation
        """
        if not isinstance(text, str):
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # URLs
        text = re.sub(r"<.*?>", "", text)                    # HTML tags
        text = re.sub(r"\d+", "", text)                      # digits
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def load_and_prepare_data(self) -> Tuple[pd.Series, pd.Series]:
        print(f"[INFO] Loading dataset from {self.csv_path}")
        df = pd.read_csv(self.csv_path)

        if self.text_column not in df.columns or self.label_column not in df.columns:
            raise ValueError(
                f"CSV must contain '{self.text_column}' and '{self.label_column}' columns."
            )

        df = df[[self.text_column, self.label_column]].dropna()

        print("[INFO] Cleaning text data...")
        df[self.text_column] = df[self.text_column].apply(self.clean_text)

        X = df[self.text_column]
        y = df[self.label_column]

        print(f"[INFO] Total records after cleaning: {len(df)}")
        return X, y

    def train_test_split_vectorize(self, X: pd.Series, y: pd.Series) -> None:
        print("[INFO] Splitting into train and test sets...")
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        print("[INFO] Vectorizing text using TF-IDF...")
        self.X_train = self.vectorizer.fit_transform(X_train_raw)
        self.X_test = self.vectorizer.transform(X_test_raw)
        self.y_train = y_train
        self.y_test = y_test

        print(f"[INFO] Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")

    # ------------ Model Training ------------ #

    def _evaluate_model(self, name: str, model: Any) -> ModelResult:
        print(f"[INFO] Evaluating model: {name}")
        y_pred = model.predict(self.X_test)

        accuracy = accuracy_score(self.y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average="weighted", zero_division=0
        )

        print(f"[RESULT] {name}")
        print(f"  Accuracy : {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall   : {recall:.4f}")
        print(f"  F1-score : {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(self.y_test, y_pred))
        print("-" * 60)

        return ModelResult(
            name=name,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            model=model,
        )

    def train_all_models(self) -> None:
        print("[INFO] Training multiple models...")

        models: Dict[str, Any] = {
            "Logistic Regression": LogisticRegression(max_iter=200, n_jobs=-1),
            "Linear SVM": LinearSVC(),
            "Passive Aggressive": PassiveAggressiveClassifier(max_iter=1000),
        }

        for name, clf in models.items():
            print(f"[INFO] Training {name}...")
            clf.fit(self.X_train, self.y_train)
            result = self._evaluate_model(name, clf)
            self.trained_models.append(result)

        self.trained_models.sort(key=lambda m: m.f1, reverse=True)

    # ------------ Save / Load Best Model ------------ #

    def get_best_model(self) -> ModelResult:
        if not self.trained_models:
            raise RuntimeError("No models trained yet.")
        best = self.trained_models[0]
        print(f"[INFO] Best model: {best.name} (F1={best.f1:.4f})")
        return best

    def save_best_model(self, model_path: str = "best_model.joblib", vec_path: str = "vectorizer.joblib") -> None:
        best = self.get_best_model()
        print(f"[INFO] Saving best model to {model_path}")
        joblib.dump(best.model, model_path)
        print(f"[INFO] Saving vectorizer to {vec_path}")
        joblib.dump(self.vectorizer, vec_path)

    # ------------ Inference ------------ #

    def predict_single(self, text: str, model=None) -> str:
        if model is None:
            model = self.get_best_model().model

        clean = self.clean_text(text)
        vec = self.vectorizer.transform([clean])
        pred = model.predict(vec)[0]
        return pred


def full_training_pipeline(
    csv_path: str,
    text_col: str = "text",
    label_col: str = "label",
    model_path: str = "best_model.joblib",
    vec_path: str = "vectorizer.joblib",
):
    detector = FakeNewsDetector(
        csv_path=csv_path,
        text_column=text_col,
        label_column=label_col,
    )

    X, y = detector.load_and_prepare_data()
    detector.train_test_split_vectorize(X, y)
    detector.train_all_models()
    detector.save_best_model(model_path=model_path, vec_path=vec_path)
    print("[INFO] Training pipeline completed successfully.")


if __name__ == "__main__":
    # Change this to your dataset file name
    full_training_pipeline(csv_path="news.csv")
