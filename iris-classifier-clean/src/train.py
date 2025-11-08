import argparse
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


@dataclass
class TrainResult:
    accuracy: float
    y_test: list
    y_pred: list
    labels: list


def train_and_evaluate(test_size: float = 0.2, random_state: int = 42) -> TrainResult:
    iris = load_iris()
    X, y = iris.data, iris.target
    labels = iris.target_names.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    os.makedirs("outputs", exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots()
    disp.plot(ax=ax, colorbar=False)
    plt.title("Confusion Matrix: Iris Decision Tree")
    plt.tight_layout()
    figpath = os.path.join("outputs", "confusion_matrix.png")
    plt.savefig(figpath, dpi=150)
    plt.close(fig)
    return TrainResult(accuracy=acc, y_test=y_test.tolist(), y_pred=y_pred.tolist(), labels=labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Decision Tree on the Iris dataset.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_and_evaluate(test_size=args.test_size, random_state=args.random_state)
    print(f"Accuracy: {result.accuracy:.3f}")
    print("Saved: outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
