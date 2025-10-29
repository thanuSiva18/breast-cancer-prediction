# Breast Cancer Prediction Using Logistic Regression

A clean, well-documented Jupyter Notebook project that demonstrates how to predict breast cancer diagnosis (Malignant vs. Benign) using a Logistic Regression classifier implemented with scikit-learn. The notebook (breast_cancer_prediction.ipynb) covers end-to-end machine learning workflow steps: data loading, exploratory data analysis (EDA), preprocessing, model training, evaluation, and a predictive system demo.

---

Table of Contents
- [Project Summary](#project-summary)
- [Dataset](#dataset)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Notebook Walkthrough (Cell-by-cell Summary)](#notebook-walkthrough-cell-by-cell-summary)
- [How Predictions Work (Example)](#how-predictions-work-example)
- [Reproducibility & Important Hyperparameters](#reproducibility--important-hyperparameters)
- [Possible Improvements & Next Steps](#possible-improvements--next-steps)
- [Credits](#credits)
- [License](#license)
- [Contact](#contact)

---

## Project Summary

This project trains a Logistic Regression model on the popular sklearn `breast_cancer` dataset to classify whether a tumor is malignant (M) or benign (B). The notebook demonstrates:

- Loading the dataset and converting to a Pandas DataFrame
- Exploratory data analysis (summary statistics, target distribution, visualizations)
- Preprocessing and train/test splitting with stratification
- Training a Logistic Regression classifier
- Evaluating performance with accuracy, classification report, and confusion matrix
- Building a small predictive system to classify a single sample

This notebook is suitable for beginners who want to see a complete supervised learning pipeline implemented in Python.

---

## Dataset

- Source: scikit-learn's built-in `load_breast_cancer()` dataset
- Instances: 569
- Features: 30 numeric features (mean, error, worst measurements of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension)
- Target: Binary label
  - 0 — Malignant
  - 1 — Benign

This dataset is clean (no missing values) and well-suited for demonstrating classical ML workflows.

---

## Key Results

- Training accuracy: **95.82%**
- Test accuracy: **96.49%**
- Classification report (on test set) shows:
  - Malignant F1-score: ~0.95
  - Benign F1-score: ~0.97
- Confusion matrix and heatmap included in the notebook

These metrics indicate a strong performance with this straightforward model on the dataset.

---

## Repository Structure

- `breast_cancer_prediction.ipynb` — Main Jupyter Notebook with full analysis, training, evaluation, and prediction demo.
- `README.md` — This file.
- (Optional) `requirements.txt` — List of Python dependencies (see Requirements section).
- (Optional) `data/` — Not required (dataset is loaded from sklearn).

---

## Requirements

Minimum recommended environment:

- Python 3.8+
- scikit-learn >= 1.0
- pandas
- numpy
- matplotlib
- seaborn
- jupyter / JupyterLab (optional for running the notebook interactively)

You can install the required packages with pip:

```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt`, install manually:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

---

## Installation

1. Clone (or download) the repository to your local machine.
2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate      # Windows
   ```
3. Install dependencies (see above).

---

## How to Run

- Option A — Using Jupyter Notebook / JupyterLab:
  1. Launch Jupyter:
     ```bash
     jupyter notebook
     ```
  2. Open `breast_cancer_prediction.ipynb` and run cells sequentially.

- Option B — Google Colab:
  1. Upload the notebook to Google Drive and open with Colab, or directly open the notebook in Colab (if stored on GitHub).
  2. Run the cells.

The notebook is self-contained and uses scikit-learn's built-in dataset, so no additional downloading is required.

---

## Notebook Walkthrough (Cell-by-cell Summary)

1. Title / Project description (Markdown)
2. Docstring summary (Python)
3. Import required libraries and set plotting styles (pandas, numpy, matplotlib, seaborn, sklearn)
4. Load dataset from sklearn and create a Pandas DataFrame
5. Add `label` column (0: Malignant, 1: Benign) and print rows, shape, and dataset info
6. EDA:
   - Display head and tail of the DataFrame
   - Print dataset shape and summary statistics
   - Check missing values (none)
   - Visualize target distribution (countplot)
7. Data preprocessing:
   - Define features X and target Y
   - Train/test split with `test_size=0.2`, `random_state=2`, `stratify=Y`
8. Model training:
   - Train a `LogisticRegression(max_iter=5000)` on the training set
9. Model evaluation:
   - Compute accuracy on training and test sets
   - Display classification report (precision, recall, f1-score)
   - Plot confusion matrix heatmap
10. Predictive system:
    - Convert a tuple of 30 feature values into the correct shape
    - Use `model.predict()` and interpret output (0 → Malignant, 1 → Benign)
    - Print interpretation

---

## How Predictions Work (Example)

Inside the notebook there's an example demonstrating how to make a prediction for a single sample:

```python
# sample tuple of 30 feature values (example from the notebook)
input_data = (13.54, 14.36, 87.46, 566.3, 0.09779, ... , 0.07259)

# convert, reshape and predict:
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
prediction = model.predict(input_data_reshaped)

# interpret:
if prediction[0] == 0:
    print("MALIGNANT")
else:
    print("BENIGN")
```

Note: scikit-learn warns if the input doesn't include column names when the model was trained with feature names — this warning is harmless for single predictions but can be silenced by passing a DataFrame with matching column names.

---

## Reproducibility & Important Hyperparameters

- Random seed: `random_state=2` in `train_test_split` ensures reproducible splits.
- Stratification: `stratify=Y` preserves class balance across train/test sets.
- `LogisticRegression(max_iter=5000)` ensures convergence with the default solver for this dataset.
- The dataset and code are deterministic given the parameters above. If you change `random_state` or choose different preprocessing steps (scaling, feature selection), results may change.

---

## Possible Improvements & Next Steps

If you want to improve or expand this project, consider:

- Feature scaling (StandardScaler or MinMaxScaler) — helpful for regularized models.
- Feature selection (L1-based selection, Recursive Feature Elimination).
- Dimensionality reduction (PCA) and visualizing principal components.
- Hyperparameter tuning and cross-validation (GridSearchCV or RandomizedSearchCV).
- Trying other models: SVM, Random Forest, Gradient Boosting, XGBoost.
- Creating a pipeline with preprocessing and estimator using scikit-learn `Pipeline`.
- Implementing k-fold cross validation and plotting learning curves.
- Building a small web app (Flask / FastAPI / Streamlit) that serves the trained model.

---

## Credits

- Dataset: scikit-learn (Breast Cancer Wisconsin Diagnostic dataset)
- Libraries: scikit-learn, pandas, numpy, matplotlib, seaborn

---

## License

This project is provided under the MIT License. Feel free to reuse and adapt the code — attribution appreciated.

---

## Contact

Maintainer / Author: screenmall777-cell

If you have questions, suggestions or improvements, open an issue or reach out directly (link to GitHub profile / email in your repo).

---

Thank you for exploring this project — happy modeling!
