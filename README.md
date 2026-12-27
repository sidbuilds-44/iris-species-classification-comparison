# Iris Species Classification — Model Comparison

A multi-class classification project predicting Iris species (`Species`: `0` / `Iris-setosa`, `1` / `Iris-versicolor`, `2` / `Iris-virginica`) from `Iris.csv` (150 samples, 50 per class, no missing values; 80/20 train-test split with `random_state=42`, 30 test samples) and comparing **Logistic Regression**, **K-Nearest Neighbors (KNN)**, and **Gaussian Naive Bayes** in `scikit-learn`.

## Models & Results

All three models achieved **100% accuracy** on the 30-sample held-out test set (`10` setosa, `9` versicolor, `11` virginica):

| Model | Key Configuration | Test Accuracy | Macro / Weighted F1 | Confusion Matrix |
| :--- | :--- | :---: | :---: | :--- |
| **Logistic Regression** | `max_iter=1000`, unscaled | **1.00** | 1.00 | `[[10, 0, 0], [0, 9, 0], [0, 0, 11]]` |
| **KNN** | `n_neighbors=5`, unscaled | **1.00** | 1.00 | `[[10, 0, 0], [0, 9, 0], [0, 0, 11]]` |
| **Gaussian Naive Bayes** | Default (`var_smoothing=1e-9`), unscaled | **1.00** | 1.00 | `[[10, 0, 0], [0, 9, 0], [0, 0, 11]]` |

## Project Structure

```text
iris-species-classification-comparison/
├── Iris.csv
├── iris_classification_comparison.ipynb
└── README.md
```

## Getting Started

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/iris-species-classification-comparison.git
   cd iris-species-classification-comparison
   ```
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn jupyter
   ```
3. Open `iris_classification_comparison.ipynb` in Jupyter and run the cells in order.

## Caveats & Notes

- **`Id` column leakage / artifact:** `x` currently drops only `Species`, leaving `Id` (`1`–`150`) as a feature. Because `Iris.csv` is ordered by species, `Id` strongly correlates with the class label—drop `Id` before training for a realistic botanical classifier.
- **Typo in notebook output:** The print label for Naive Bayes in the evaluation cell reads `"Haive Bayes"` (should be `"Gaussian Naive Bayes"`).
- **Small test set & no scaling:** With 30 test samples on a classic linearly separable/well-separated dataset, 1.00 accuracy can mask sensitivity to `random_state` or feature scaling; adding `StandardScaler` inside a `Pipeline` and stratified cross-validation is a good next step.
````[cite: 6]

---

## Quick Cleanup Tip Before Pushing

* Drop `Id` (`x = df.drop(["Id", "Species"], axis=1)`) and re-run so the model learns from flower measurements rather than row order[cite: 6].
* Fix the `"Haive Bayes"` label and remove the trailing empty cell if you want a clean diff[cite: 6].
* Add a `.gitignore` (`.ipynb_checkpoints/`, `__pycache__/`) and `requirements.txt` (`pandas`, `scikit-learn`, `jupyter`).
