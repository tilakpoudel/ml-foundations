# Machine Learning - CACS456

This repository contains a notebook-guided study package based on the topics in [ML-BCA8-syallabus.pdf](ML-BCA8-syallabus.pdf).

## Notebooks

| Unit | Notebook | Main topics |
|---|---|---|
| 1 | [Unit 1](notebooks/unit_01_introduction.ipynb) | ML history, types, data splits, feasibility, bias-variance, learning curves |
| 2 | [Unit 2](notebooks/unit_02_supervised_learning.ipynb) | Regression, perceptron/neural network, decision trees, SVM |
| 3 | [Unit 3](notebooks/unit_03_bayesian_instance.ipynb) | Bayes rule, Naive Bayes, belief networks, KNN |
| 4 | [Unit 4](notebooks/unit_04_unsupervised.ipynb) | K-means, hierarchical clustering, semi-supervised learning, PCA |
| 5 | [Unit 5](notebooks/unit_05_evaluation.ipynb) | Confusion matrix, accuracy, recall, precision, ROC, costs, confidence intervals |

## Virtual environment setup

Python 3.10 or newer is recommended. Use a virtual environment so this course's packages do not change the rest of your system.

### macOS or Linux

Open a terminal in the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-foundations --display-name "Python (ml-foundations)"
python -m jupyter lab
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-foundations --display-name "Python (ml-foundations)"
python -m jupyter lab
```

If PowerShell blocks activation, permit scripts only for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Windows Command Prompt

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-foundations --display-name "Python (ml-foundations)"
python -m jupyter lab
```

Verify that Jupyter is using the correct environment:

```bash
which python       # macOS/Linux
where python       # Windows
python --version
python -m pip show scikit-learn
```

In JupyterLab, choose **Kernel > Change Kernel > Python (ml-foundations)**. The virtual environment can be removed by deleting `.venv`; it is ignored by Git.

To stop the environment:

```bash
deactivate
```

If packages or notebooks stop working later, rebuild the environment:

```bash
deactivate                 # if already active
rm -rf .venv               # macOS/Linux
python3 -m venv .venv      # macOS/Linux
.venv\Scripts\Activate.ps1 # Windows PowerShell
python -m pip install -r requirements.txt
```

## Dataset strategy

The notebooks first use stable scikit-learn datasets so they can run without Kaggle credentials:

- Breast Cancer Wisconsin
- Diabetes
- Iris

Each notebook also provides Kaggle dataset links for a real-world lab or project extension.

## Recommended learning flow

1. Read the theory and formula.
2. Run the diagram and data setup cells.
3. Predict the output before changing code.
4. Complete the practice questions using the hints.
5. Modify a parameter and explain what changed.
6. Finish with the mini-project in each unit.

## Laboratory works

Submit each lab as a completed notebook plus a short PDF or Markdown report containing screenshots, formula calculations, metric tables, and conclusions.

### Lab 1: Train, validate, and test a classifier

**Unit:** 1  
**Dataset:** Breast Cancer Wisconsin (`load_breast_cancer`)  
**Tasks:**
1. Split the data into training, validation, and test sets using stratification.
2. Compare at least two feature-complexity or model-complexity settings.
3. Plot training and validation learning curves.
4. Use the test set only once for the final report.
5. Diagnose high bias or high variance from the curves.

**Expected output:** split sizes, learning-curve figure, final test accuracy, and a short bias-variance explanation.

### Lab 2: Compare supervised models

**Unit:** 2  
**Dataset:** Diabetes for regression and Breast Cancer Wisconsin for classification  
**Tasks:**
1. Fit `LinearRegression` and report RMSE and R-squared.
2. Train a decision tree and an RBF SVM using a pipeline.
3. Compare train/test accuracy with at least 5-fold cross-validation.
4. Plot a decision-tree result and compare preprocessing requirements.

**Expected output:** regression table, classification table, cross-validation means, tree plot, and model recommendation.

### Lab 3: Bayesian and nearest-neighbor classification

**Unit:** 3  
**Dataset:** Breast Cancer Wisconsin or Kaggle SMS Spam Collection  
**Tasks:**
1. Calculate one Bayes posterior by hand and verify it in Python.
2. Train `GaussianNB` or `MultinomialNB`.
3. Train KNN for several values of `k`.
4. Scale features before KNN and plot accuracy against `k`.
5. Compare 5-fold cross-validation results.

**Expected output:** handwritten or Markdown Bayes calculation, KNN plot, and NB/KNN comparison table.

### Lab 4: Customer or iris clustering

**Unit:** 4  
**Dataset:** Iris (`load_iris`) or Kaggle Mall Customer Segmentation  
**Tasks:**
1. Standardize the features.
2. Test Euclidean and Manhattan distance concepts.
3. Produce a K-means elbow plot for `K = 1` to `8`.
4. Produce a hierarchical clustering dendrogram.
5. Apply PCA and report the explained variance of two components.

**Expected output:** elbow plot, dendrogram, PCA plot, chosen `K`, and cluster interpretation.

### Lab 5: Cost-sensitive model evaluation

**Unit:** 5  
**Dataset:** Breast Cancer Wisconsin or Kaggle Credit Card Fraud  
**Tasks:**
1. Generate and display a confusion matrix.
2. Calculate accuracy, sensitivity, specificity, precision, recall, and cost.
3. Plot an ROC curve and report ROC AUC.
4. Try at least three classification thresholds.
5. Calculate a bootstrap 95% ROC-AUC confidence interval.

**Expected output:** confusion matrices for each threshold, ROC figure, cost table, interval, and recommended threshold.

### Lab report template

Use these sections in every lab report:

1. **Objective**
2. **Dataset and features**
3. **Preprocessing**
4. **Method and formulas**
5. **Results: figures and tables**
6. **Discussion**
7. **Conclusion and future improvement**


