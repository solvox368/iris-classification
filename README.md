# Task 1 — Iris Flower Classification

## Objective
Classify Iris flowers into Setosa, Versicolor and Virginica using sepal and petal measurements.

## Dataset
The classic 150-record Iris dataset bundled with scikit-learn. `iris_dataset.csv` contains the data used for this recorded run.

## Workflow
- Exploratory scatter plot and feature histograms.
- Stratified 80/20 train/test split (`random_state=42`).
- StandardScaler + Logistic Regression pipeline.
- Accuracy, precision, recall, F1-score and confusion matrix.

## Recorded result
Test accuracy: **93.33%** on 30 held-out records. See `results.txt`.

## Run
```bash
python -m pip install -r requirements.txt
python train_iris.py
```
