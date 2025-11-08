# Iris Classifier (Decision Tree)

## Overview
End-to-end ML example for the Iris dataset using scikit-learn. Trains a decision-tree classifier and evaluates it with accuracy and a confusion matrix.

## Quick start
```bash
git clone https://github.com/<YOUR_USERNAME>/iris-classifier.git
cd iris-classifier
python -m venv venv && source venv/bin/activate  # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
```

## Project structure
```text
iris-classifier/
├── data/
├── notebooks/
│   └── iris_model.ipynb
├── src/
│   └── train.py
├── tests/
│   └── test_train.py
├── outputs/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## CLI usage
```bash
python src/train.py --test-size 0.2 --random-state 42
```
Saves `outputs/confusion_matrix.png` and prints accuracy.

## License
MIT
