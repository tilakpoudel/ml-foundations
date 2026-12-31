import json
import uuid
from pathlib import Path


NOTEBOOK_DIR = Path("notebooks")
NOTEBOOK_DIR.mkdir(exist_ok=True)


def new_notebook(title):
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": uuid.uuid4().hex[:8],
                "metadata": {},
                "source": [f"# {title}\n"]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def md(nb, text):
    nb["cells"].append({
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": text.strip().splitlines(keepends=True)
    })


def code(nb, text):
    nb["cells"].append({
        "cell_type": "code",
        "id": uuid.uuid4().hex[:8],
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True)
    })


def setup(nb):
    md(nb, """
## 0. Setup and dataset policy

The primary examples use stable datasets bundled with scikit-learn so the notebooks run locally. Where the syllabus topic is commonly taught with Kaggle data, an original Kaggle link is also listed.

```bash
pip install -r requirements.txt
```

Run the setup cell once before the practical exercises.
""")
    code(nb, """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
plt.style.use("default")
print("Setup complete")
""")


# Unit 1
nb = new_notebook("Unit 1 - Introduction to Machine Learning")
md(nb, """
> **Course:** CACS456 - Machine Learning (BCA 8)

## Learning objectives

By the end of this unit you should be able to:
- Distinguish supervised, unsupervised, and reinforcement learning.
- Explain training, validation, and test data.
- Describe learning feasibility, error/noise, bias, variance, and generalization.
- Read learning curves and choose an appropriate model complexity.

## 1.1 A brief machine-learning map

```mermaid
flowchart LR
    A[Data] --> B[Features X]
    B --> C[Learning algorithm]
    C --> D[Model f-hat]
    D --> E[Prediction]
    F[Labels y] --> C
```

**History in one sentence:** early statistical pattern recognition and the perceptron influenced today's neural networks and data-driven optimization.
""")
setup(nb)
md(nb, """
## 1.2 Learning types

| Type | Available information | Example |
|---|---|---|
| Supervised | Inputs plus target labels | Predict spam / not spam |
| Unsupervised | Inputs only | Customer segmentation |
| Reinforcement | State, action, reward | Game or robot control |

**Key concept:** supervised learning estimates a function $\\hat y=f(x)$ from examples $(x_i,y_i)$.

**Brain-neuron analogy:** biological neurons receive signals and activate; artificial neurons receive weighted inputs and pass a nonlinear activation. This is inspiration, not a literal copy of the brain.
""")
code(nb, """
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer(as_frame=True)
df = cancer.frame
df.head()
""")
md(nb, """
## 1.2A Practical example: predict house prices

### Problem

Given property and location features, predict a continuous house-value target. This is a **supervised regression** problem because every example has a numerical target.

**Real-world target:** median house value in California districts.

**Possible uses:** property valuation, buying/selling guidance, tax estimation, and market analysis.

This example uses scikit-learn's California Housing dataset. For a Kaggle lab, the [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dataset uses sale price and many house attributes.

### Why data understanding comes before implementation

Before fitting an algorithm, answer:

- What is the unit of the target?
- Which features describe location, size, age, or quality?
- Which variables are numeric or categorical?
- Are there missing values or outliers?
- Could a feature leak the answer or be unavailable at prediction time?
""")
code(nb, """
try:
    from sklearn.datasets import fetch_california_housing

    housing = fetch_california_housing(as_frame=True)
    housing_df = housing.frame.copy()
    housing_X = housing.data
    housing_y = housing.target
    housing_source = "California Housing"
except Exception as exc:
    # The fallback keeps the notebook runnable without a network download.
    from sklearn.datasets import make_regression

    synthetic_X, synthetic_y = make_regression(
        n_samples=1200,
        n_features=5,
        noise=12,
        random_state=42
    )
    synthetic_columns = [
        "area_sqft", "bedrooms", "age_years",
        "distance_km", "school_score"
    ]
    housing_X = pd.DataFrame(synthetic_X, columns=synthetic_columns)
    housing_X["area_sqft"] = housing_X["area_sqft"] * 500 + 1800
    housing_X["bedrooms"] = np.clip(
        np.round(housing_X["bedrooms"] * 1.2 + 3), 1, 6
    )
    housing_X["age_years"] = np.clip(
        np.abs(housing_X["age_years"] * 8 + 25), 0, 100
    )
    housing_y = pd.Series(
        np.clip(synthetic_y * 20 + 350000, 50000, 1200000),
        name="house_price"
    )
    housing_df = housing_X.copy()
    housing_df["house_price"] = housing_y
    housing_source = "Synthetic house-price fallback"
    print("Network-backed housing data unavailable:", type(exc).__name__)

print("Housing source:", housing_source)
print("Shape:", housing_df.shape)
display(housing_df.head())
""")
code(nb, """
print("Target summary:")
display(housing_df.iloc[:, -1].describe())

print("Missing values:", int(housing_df.isna().sum().sum()))
print("Duplicate rows:", int(housing_df.duplicated().sum()))

housing_df.iloc[:, :6].hist(bins=30, figsize=(12, 7))
plt.suptitle("Distribution of selected housing features")
plt.tight_layout()
plt.show()
""")
md(nb, """
### Train-validation-test design

Use a 60/20/20 split when there are enough examples:

- **Training:** learn coefficients.
- **Validation:** compare candidate feature or model complexity.
- **Test:** calculate one final unbiased estimate after the model is selected.

For this introduction, compare:

1. A **mean baseline** that predicts the training average.
2. A **linear model** using all available housing features.
3. A more flexible model using polynomial features on a small subset.
""")
code(nb, """
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

# Create reproducible 60/20/20 splits.
house_train, house_holdout, price_train, price_holdout = train_test_split(
    housing_X, housing_y, test_size=0.40, random_state=42
)
house_validation, house_test, price_validation, price_test = train_test_split(
    house_holdout, price_holdout, test_size=0.50, random_state=42
)

print("Train:", len(house_train),
      "Validation:", len(house_validation),
      "Test:", len(house_test))

# Baseline: always predict the mean training house value.
baseline_value = price_train.mean()
baseline_predictions = np.repeat(
    baseline_value, len(price_validation)
)

baseline_mae = mean_absolute_error(
    price_validation, baseline_predictions
)
baseline_rmse = mean_squared_error(
    price_validation, baseline_predictions
) ** 0.5

print("Baseline validation MAE:", round(baseline_mae, 3))
print("Baseline validation RMSE:", round(baseline_rmse, 3))
""")
code(nb, """
# Linear model pipeline.
linear_house_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)
linear_house_model.fit(house_train, price_train)

linear_predictions = linear_house_model.predict(house_validation)

linear_mae = mean_absolute_error(
    price_validation, linear_predictions
)
linear_rmse = mean_squared_error(
    price_validation, linear_predictions
) ** 0.5
linear_r2 = r2_score(price_validation, linear_predictions)

print("Linear validation MAE:", round(linear_mae, 3))
print("Linear validation RMSE:", round(linear_rmse, 3))
print("Linear validation R-squared:", round(linear_r2, 3))

plt.scatter(price_validation, linear_predictions, alpha=0.25)
plt.plot(
    [price_validation.min(), price_validation.max()],
    [price_validation.min(), price_validation.max()],
    "r--", label="Perfect prediction"
)
plt.xlabel("Actual median house value")
plt.ylabel("Predicted median house value")
plt.title("Actual vs predicted house values")
plt.legend()
plt.grid(alpha=0.2)
plt.show()
""")
code(nb, """
# Compare one-feature polynomial complexity.
feature_name = (
    "MedInc" if "MedInc" in housing_X.columns
    else "area_sqft"
)

polynomial_results = []

for degree in [1, 2, 3]:
    polynomial_model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )
    polynomial_model.fit(
        house_train[[feature_name]], price_train
    )
    degree_predictions = polynomial_model.predict(
        house_validation[[feature_name]]
    )

    polynomial_results.append({
        "degree": degree,
        "validation_mae": mean_absolute_error(
            price_validation, degree_predictions
        ),
        "validation_rmse": mean_squared_error(
            price_validation, degree_predictions
        ) ** 0.5,
        "validation_r2": r2_score(
            price_validation, degree_predictions
        ),
    })

polynomial_table = pd.DataFrame(polynomial_results)
display(polynomial_table.round(3))

plt.plot(
    polynomial_table["degree"],
    polynomial_table["validation_rmse"],
    marker="o"
)
plt.xlabel("Polynomial degree")
plt.ylabel("Validation RMSE")
plt.title("House-price feature complexity")
plt.xticks([1, 2, 3])
plt.grid(alpha=0.3)
plt.show()
""")
code(nb, """
residuals = price_validation - linear_predictions

plt.scatter(linear_predictions, residuals, alpha=0.25)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted house value")
plt.ylabel("Residual (actual - predicted)")
plt.title("House-price residual plot")
plt.grid(alpha=0.2)
plt.show()

print("Residual mean:", round(residuals.mean(), 3))
""")
md(nb, """
### Interpretation

- A negative residual means the model overpredicted.
- A positive residual means the model underpredicted.
- Curved residual patterns may indicate missing nonlinear relationships.
- Larger residual spread for expensive houses may indicate **heteroscedasticity**.
- RMSE penalizes large errors more strongly than MAE.
- R-squared measures how much target variation is explained relative to a mean baseline.

### Possible variations

1. Remove or transform an extreme target or feature value.
2. Compare 60/20/20 and 70/15/15 splits.
3. Try only location features versus all features.
4. Use 5-fold cross-validation instead of one validation split.
5. Fit polynomial features of degree 1 and 2.
6. Predict natural-log price to reduce extreme-value influence.
7. Compare performance with MAE rather than only RMSE.

### Final house-price test

Select the preferred model using validation data only. Then combine training and validation data, fit it again, and report test MAE, RMSE, and R-squared once.
""")
md(nb, """
## 1.3 Training, validation, and test data

```mermaid
pie title Typical held-out split
    "Training" : 60
    "Validation" : 20
    "Test" : 20
```

- **Training set:** fit model parameters.
- **Validation set:** select hyperparameters and compare models.
- **Test set:** report final unseen performance once.

The train-validation-test split can be $60/20/20$ or, for small datasets, cross-validation.

**Formula - sample mean error:**

$$E_{in}(h)=\\frac{1}{N}\\sum_{i=1}^{N}L(h(x_i),y_i)$$

For squared error, $L=(h(x_i)-y_i)^2$.
""")
code(nb, """
X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print("Training rows:", len(X_train), "Test rows:", len(X_test))
print("Positive class means benign=1:", y.mean())
""")
md(nb, """
## 1.4 Feasibility of learning

A useful model need not reproduce every training example. Feasibility asks whether available samples and a hypothesis set are sufficient to estimate a target function with small, controllable error.

The **generalization gap** is approximately:

$$\\text{gap}=E_{out}(h)-E_{in}(h)$$

**Error versus noise:** error can come from model mismatch or chance; noise means the observed target may be imperfect or random. Irreducible noise cannot be removed by a better model.

## 1.5 Bias-variance trade-off

$$E[(y-\\hat f(x))^2]
=\\text{Bias}(\\hat f(x))^2
+\\text{Var}(\\hat f(x))
+\\sigma^2$$

- High bias: underfitting.
- High variance: overfitting.
- The goal is low total error, not zero training error.
""")
code(nb, """
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

degrees = [1, 2, 3]
scores = []

for degree in degrees:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )
    model.fit(X_train, y_train)
    scores.append(model.score(X_test, y_test))

plt.figure(figsize=(7, 4))
plt.plot(degrees, scores, marker="o")
plt.xlabel("Feature complexity (degree)")
plt.ylabel("Test accuracy")
plt.title("Bias-variance intuition")
plt.xticks(degrees)
plt.grid(alpha=0.3)
plt.show()

dict(zip(degrees, np.round(scores, 3)))
""")
code(nb, """
from sklearn.model_selection import learning_curve

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5,
    train_sizes=np.linspace(0.1, 1.0, 8),
    scoring="accuracy"
)

train_mean = train_scores.mean(axis=1)
val_mean = val_scores.mean(axis=1)

plt.plot(train_sizes, train_mean, marker="o", label="Training")
plt.plot(train_sizes, val_mean, marker="o", label="Validation")
plt.xlabel("Training examples")
plt.ylabel("Accuracy")
plt.title("Learning curve")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")
md(nb, """
## 1.6 Real-use examples

- **Medical screening:** breast-cancer diagnosis from measurements.
- **Email filtering:** classify spam using text features.
- **Credit risk:** estimate loan default probability.

**Dataset links**
- Kaggle: [Breast Cancer Wisconsin](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- scikit-learn fallback: built-in `load_breast_cancer`

## Practice questions

1. A model gets 99% training accuracy and 72% test accuracy. What problem is most likely?
<details><summary>Hint</summary>Compare training and test performance.</details>
<details><summary>Answer</summary>High variance / overfitting. Use regularization, simpler features, more data, or cross-validation.</details>

2. Why is a test set not used for model selection?
<details><summary>Hint</summary>Think about information leakage.</details>
<details><summary>Answer</summary>Repeated test use can cause optimistic bias because the test set indirectly affects decisions.</details>

3. Give one example of irreducible noise.
<details><summary>Hint</summary>The target is uncertain even with perfect input features.</details>
<details><summary>Answer</summary>Weather forecasts: sensors and future random variability prevent exact prediction.</details>

4. Use a learning curve to diagnose low training and validation accuracy.
<details><summary>Hint</summary>Both remain poor as data increases.</details>
<details><summary>Answer</summary>This suggests underfitting/high bias; increase model capacity or add useful features.</details>

5. Why can validation accuracy be misleading?
<details><summary>Hint</summary>Multiple comparisons and a small validation set.</details>
<details><summary>Answer</summary>Trying many hyperparameters can overfit the validation set; report final performance on test data or nested cross-validation.</details>

## Reflection

Write one paragraph: for an exam-grade prediction problem, decide between train/validation/test and cross-validation, and explain bias-variance risks.
 
## Laboratory 1A: Model complexity and generalization

### 1. Problem
Build a breast-cancer classifier that is accurate on unseen patients, not just on training examples.

### 2. Understand the data
Before modeling, inspect missing values, class balance, feature units, and target meaning. Explain every data choice in comments.
""")
code(nb, """
# Display target meaning and class counts.
print("Target classes:",
      dict(zip(cancer.target_names, [sum(y == i) for i in range(2)])))
print("Missing values:", int(df.isna().sum().sum()))
print("Feature range summary:")
display(df.iloc[:, :6].describe().T)
""")
md(nb, """
### 3. Split and implement
The test set is held back until the final model has been selected. The validation set compares model complexity.
""")
code(nb, """
# Create a 60/20/20 train-validation-test split.
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
X_validation, X_test, y_validation, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.50,
    random_state=42, stratify=y_holdout
)

print("Train:", len(X_train),
      "Validation:", len(X_validation),
      "Test:", len(X_test))
""")
code(nb, """
complexities = [0.01, 0.1, 1.0, 10.0]
validation_scores = []

for c_value in complexities:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, max_iter=3000, random_state=42)
    )
    model.fit(X_train, y_train)
    validation_scores.append(model.score(X_validation, y_validation))

plt.plot(complexities, validation_scores, marker="o")
plt.xscale("log")
plt.xlabel("Inverse regularization strength C")
plt.ylabel("Validation accuracy")
plt.title("Complexity variation")
plt.grid(alpha=0.3)
plt.show()

print("C / validation accuracy:",
      list(zip(complexities, np.round(validation_scores, 3))))
""")
md(nb, """
### 4. Interpret and vary

- Smaller `C` means stronger regularization and a lower-complexity model.
- Larger `C` permits a more flexible fit.
- Compare validation accuracy and learning curves; do not report the test score until the end.

**Variations to practice**
1. Replace 60/20/20 with 70/15/15.
2. Add polynomial features of degrees 1 and 2.
3. Replace the validation holdout with 5-fold and 10-fold cross-validation.
4. Compare accuracy with recall because false negatives may be more costly.

### 5. Final interpretation

Write a conclusion containing the selected `C`, validation evidence, test result, bias-variance diagnosis, and whether more data would probably help.
""")
with open(NOTEBOOK_DIR / "unit_01_introduction.ipynb", "w") as f:
    json.dump(nb, f, indent=2)


# Unit 2
nb = new_notebook("Unit 2 - Introduction to Supervised Learning")
md(nb, """
## Learning objectives

- Distinguish classification from regression.
- Explain linear regression, perceptron/neural networks, decision trees, and SVM.
- Identify appropriate problems for each algorithm.
- Evaluate and visualize model behavior.

## Algorithm map

```mermaid
flowchart TD
    A[Supervised data] --> B{Target type}
    B -->|Continuous| C[Regression]
    B -->|Discrete| D[Classification]
    C --> E[Linear / Polynomial Regression]
    D --> F[Perceptron / Neural Network]
    D --> G[Decision Tree]
    D --> H[Support Vector Machine]
```
""")
setup(nb)
md(nb, """
## 2.1 Linear regression

**Model**

$$\\hat y=w^T x+b$$

**Ordinary least squares objective**

$$J(w,b)=\\frac{1}{N}\\sum_{i=1}^{N}(y_i-\\hat y_i)^2$$

Use regression when the target is numerical and continuous, for example house price or sales.

**Related Kaggle datasets**
- [House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- [California housing](https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html) is a stable regression fallback.
""")
code(nb, """
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

diabetes = load_diabetes(as_frame=True)
X_reg = diabetes.data
y_reg = diabetes.target

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.25, random_state=42
)

linear = LinearRegression()
linear.fit(X_train_r, y_train_r)
pred = linear.predict(X_test_r)

print("RMSE:", mean_squared_error(y_test_r, pred) ** 0.5)
print("R2:", r2_score(y_test_r, pred))

plt.scatter(y_test_r, pred, alpha=0.7)
plt.plot([y_test_r.min(), y_test_r.max()],
         [y_test_r.min(), y_test_r.max()], "r--")
plt.xlabel("Actual disease progression")
plt.ylabel("Predicted")
plt.title("Linear regression: actual vs predicted")
plt.show()
""")
md(nb, """
## 2.2 Perceptron and neural networks

A perceptron is a linear classifier:

$$z=w^T x+b, \\quad \\hat y=\\operatorname{sign}(z)$$

Neural networks add hidden layers and nonlinear activation functions:

$$h=\\sigma(W_1x+b_1), \\qquad \\hat y=W_2h+b_2$$

We can visualize a separating boundary with two selected features.
""")
code(nb, """
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.pipeline import make_pipeline
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
X = cancer.data[:, :2]
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

perceptron = make_pipeline(StandardScaler(), Perceptron(random_state=42))
perceptron.fit(X_train, y_train)
print("Perceptron accuracy:", perceptron.score(X_test, y_test))

x0, x1 = np.meshgrid(
    np.linspace(X[:, 0].min()-1, X[:, 0].max()+1, 200),
    np.linspace(X[:, 1].min()-1, X[:, 1].max()+1, 200)
)
grid = np.c_[x0.ravel(), x1.ravel()]
Z = perceptron.predict(grid).reshape(x0.shape)

plt.contourf(x0, x1, Z, alpha=0.25)
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", s=25)
plt.xlabel(cancer.feature_names[0])
plt.ylabel(cancer.feature_names[1])
plt.title("Perceptron decision boundary")
plt.show()
""")
md(nb, """
## 2.3 Decision tree and support vector machine

A decision tree recursively partitions feature space. A common impurity is **Gini**:

$$G=1-\\sum_k p_k^2$$

An SVM seeks a maximum-margin separator:

$$\\min_{w,b}\\frac{1}{2}\\|w\\|^2 \\quad \\text{subject to} \\quad y_i(w^Tx_i+b)\\geq1$$

The soft-margin form allows controlled misclassification.
""")
code(nb, """
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

tree = DecisionTreeClassifier(max_depth=4, random_state=42)
tree.fit(X_train, y_train)
svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1))
svm.fit(X_train, y_train)

print("Tree accuracy:", accuracy_score(y_test, tree.predict(X_test)))
print("SVM accuracy:", accuracy_score(y_test, svm.predict(X_test)))

plt.figure(figsize=(14, 6))
plot_tree(tree, feature_names=cancer.feature_names,
          class_names=cancer.target_names, filled=True)
plt.title("Decision tree")
plt.show()
""")
md(nb, """
## Real-use comparison

| Algorithm | Strength | Watch out for |
|---|---|---|
| Linear regression | Interpretable numeric prediction | Linear relationship assumptions |
| Perceptron/MLP | Learns nonlinear patterns | Scaling and tuning |
| Decision tree | Human-readable rules | Overfitting |
| SVM | Strong high-dimensional classifier | Scaling and kernel choice |

**Practice 1:** Which model is best for predicting tomorrow's temperature?  
<details><summary>Hint</summary>The target is continuous.</details>
<details><summary>Answer</summary>Linear/polynomial regression or another regression model.</details>

**Practice 2:** Draw why SVM differs from ordinary nearest-neighbor classification.  
<details><summary>Hint</summary>Think about support vectors and the widest margin.</details>
<details><summary>Answer</summary>SVM learns a boundary maximizing margin; KNN memorizes local neighborhoods.</details>

**Practice 3:** Change `max_depth` from 4 to 1 and 12. Which underfits or overfits?  
<details><summary>Hint</summary>Compare training and test accuracy.</details>

**Practice 4:** Name one reason to scale features before SVM.  
<details><summary>Answer</summary>SVM distances and margin depend on feature scale.</details>

**Practice 5:** Write the Gini impurity for a node with 60 positive and 40 negative examples.  
<details><summary>Hint</summary>Use $p_{+}=0.6$, $p_{-}=0.4$.</details>
<details><summary>Answer</summary>$G=1-(0.6^2+0.4^2)=0.48$.</details>

## Laboratory 2A: Linear regression

### Problem
Predict diabetes progression using the `load_diabetes` dataset.

### Understand the data
Report feature units, target range, missing values, correlation strength, and outliers before fitting. Explain why scaling is useful for interpretation or regularization.

### Implement variations
1. Fit the mean predictor as a baseline.
2. Fit `LinearRegression`.
3. Try polynomial degrees `1`, `2`, and `3` using cross-validation.
4. Calculate RMSE, MAE, R-squared, and residual plots.

### Interpret
Explain coefficients in standardized versus original units. Look for curved residual patterns, increasing error variance, or influential observations.

## Laboratory 2B: Perceptron

### Problem
Classify breast-cancer observations using two selected features.

### Implementation
Scale the features, fit `Perceptron`, and visualize the boundary. Repeat with feature pairs and three random seeds.

### Interpretation
Identify observations near the boundary and explain missed classes. Compare the perceptron's linear boundary with the nonlinear patterns in the selected features.

## Laboratory 2C: Decision tree

### Problem
Create a classifier that also explains a prediction through a rule path.

### Implementation
Compare `max_depth` values `1`, `2`, `4`, and `None`; compare `gini` and `entropy`; change `min_samples_leaf`. Cross-validate every variation, then plot the best tree.
""")
code(nb, """
tree_variations = [
    {"max_depth": 1, "criterion": "gini", "min_samples_leaf": 1},
    {"max_depth": 4, "criterion": "gini", "min_samples_leaf": 1},
    {"max_depth": 4, "criterion": "entropy", "min_samples_leaf": 5},
    {"max_depth": None, "criterion": "gini", "min_samples_leaf": 1},
]

for params in tree_variations:
    candidate = DecisionTreeClassifier(random_state=42, **params)
    candidate.fit(X_train, y_train)
    print(params,
          "train accuracy =", round(candidate.score(X_train, y_train), 3),
          "test accuracy =", round(candidate.score(X_test, y_test), 3))
""")
md(nb, """
### Interpretation
Explain train/test differences, node impurity, feature importance, and one full prediction path. A deep tree may overfit even if its training accuracy is high.

## Laboratory 2D: Support Vector Machine

### Problem
Find a maximum-margin boundary for the breast-cancer classifier.

### Implementation
Scale features and compare linear, polynomial, and RBF kernels. Tune `C` and `gamma` with grid search and 5-fold cross-validation.
""")
code(nb, """
from sklearn.model_selection import GridSearchCV

svm_grid = make_pipeline(
    StandardScaler(),
    SVC()
)

param_grid = {
    "svc__kernel": ["linear", "rbf", "poly"],
    "svc__C": [0.1, 1, 10],
    "svc__gamma": ["scale", 0.01, 0.1],
}

search = GridSearchCV(svm_grid, param_grid,
                      cv=5, scoring="accuracy")
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print("Best cross-validation accuracy:",
      round(search.best_score_, 3))
print("Held-out accuracy:",
      round(search.score(X_test, y_test), 3))
""")
md(nb, """
### Interpretation
Explain support vectors, the effect of `C`, kernel choice, scaling, and the margin. Compare the selected SVM with the decision tree and interpret why the methods can disagree.
""")
with open(NOTEBOOK_DIR / "unit_02_supervised_learning.ipynb", "w") as f:
    json.dump(nb, f, indent=2)


# Unit 3
nb = new_notebook("Unit 3 - Bayesian and Instance-Based Learning")
md(nb, """
## Learning objectives

- Apply conditional probability and Bayes' rule.
- Explain likelihood, prior, evidence, and posterior.
- Read a Bayesian belief network.
- Use K-nearest neighbors and choose $k$.

## 3.1 Bayes' rule

$$P(C|x)=\\frac{P(x|C)P(C)}{P(x)}$$

- **Prior:** $P(C)$
- **Likelihood:** $P(x|C)$
- **Evidence:** $P(x)$
- **Posterior:** $P(C|x)$
""")
setup(nb)
md(nb, """
## Bayesian spam example

Suppose a "free" message has:

- $P(\\text{free}|spam)=0.30$
- $P(\\text{free}|ham)=0.05$
- $P(spam)=0.40$, $P(ham)=0.60$

Calculate the posterior probability that the message is spam.
""")
code(nb, """
p_free_given_spam = 0.30
p_free_given_ham = 0.05
p_spam = 0.40
p_ham = 0.60

p_free = p_free_given_spam*p_spam + p_free_given_ham*p_ham
p_spam_given_free = p_free_given_spam*p_spam/p_free

print("P(free):", p_free)
print("P(spam | free):", p_spam_given_free)
""")
md(nb, """
## 3.2 Bayesian belief network

```mermaid
flowchart LR
    Weather --> Sprinkler
    Weather --> WetGrass
    Sprinkler --> WetGrass
```

Nodes represent random variables and arrows represent conditional dependencies. A network with two parents uses a conditional probability table:

$$P(WetGrass | Sprinkler, Weather)$$
""")
code(nb, """
states = ["No", "Yes"]
sprinkler = [0.3, 0.7]
print("Example prior P(sprinkler=No/Yes):", dict(zip(states, sprinkler)))

from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.25,
    random_state=42, stratify=cancer.target
)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
print("Gaussian Naive Bayes accuracy:",
      accuracy_score(y_test, gnb.predict(X_test)))
""")
md(nb, """
## 3.3 K-nearest neighbors

For a query $x$, KNN:
1. Find the $k$ closest training points.
2. Use majority vote for classification or mean for regression.

Distance example:

$$d(p,q)=\\sqrt{\\sum_j(p_j-q_j)^2}$$

Always scale features because Euclidean distance depends on units.
""")
code(nb, """
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

k_values = range(1, 21)
accuracy = []

for k in k_values:
    knn = make_pipeline(StandardScaler(),
                        KNeighborsClassifier(n_neighbors=k))
    knn.fit(X_train, y_train)
    accuracy.append(knn.score(X_test, y_test))

plt.plot(list(k_values), accuracy, marker="o")
plt.xlabel("k")
plt.ylabel("Test accuracy")
plt.title("KNN: effect of k")
plt.grid(alpha=0.3)
plt.show()
print("Best k:", list(k_values)[int(np.argmax(accuracy))])
""")
md(nb, """
## Real-use examples

- **Medical diagnosis:** posterior probability from symptoms.
- **Spam detection:** Naive Bayes based on word probabilities.
- **Recommendation/credit:** KNN finds similar users or applications.

**Kaggle links**
- [Spam SMS Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Practice questions

1. A diagnostic has 95% sensitivity and 90% specificity. Is this sufficient to calculate posterior disease probability?
<details><summary>Hint</summary>Also require disease prevalence and Bayes' rule.</details>

2. What is the posterior if $P(D)=0.01$, $P(+|D)=0.95$, $P(+|\\neg D)=0.10$?
<details><summary>Hint</summary>Compute $P(+)$ using both disease states.</details>
<details><summary>Answer</summary>$P(D|+)=(0.95\\times0.01)/(0.95\\times0.01+0.10\\times0.99)=0.0876$.</details>

3. Naive Bayes is called "naive" because it assumes what?
<details><summary>Answer</summary>Conditional independence of features given the class.</details>

4. What happens to KNN with $k=1$ and $k=N$?
<details><summary>Hint</summary>Consider variance and bias.</details>
<details><summary>Answer</summary>$k=1$ is high variance/noisy; $k=N$ predicts the majority class and may underfit.</details>

5. Why must KNN use scaled features for Euclidean distance?
<details><summary>Answer</summary>Features with larger numeric ranges can dominate the distance.</details>

## Mini-project

Implement GaussianNB and KNN on the Breast Cancer dataset. Compare accuracy and a 5-fold cross-validation mean. Use scaling for KNN.
 
## Laboratory 3A: Posterior probability

### Problem
Calculate how a positive test changes disease probability.

### Implement
Use the formula below for prevalence values `0.01`, `0.10`, and `0.50`:

$$P(D|+) = \\frac{P(+|D)P(D)}
{P(+|D)P(D)+P(+|\\neg D)P(\\neg D)}$$
""")
code(nb, """
for prevalence in [0.01, 0.10, 0.50]:
    sensitivity = 0.95
    false_positive_rate = 0.10
    evidence = sensitivity*prevalence + false_positive_rate*(1-prevalence)
    posterior = sensitivity*prevalence/evidence
    print("Prevalence =", prevalence,
          "Posterior positive-test probability =", round(posterior, 4))
""")
md(nb, """
### Interpret
Explain why equal test accuracy does not imply equal patient risk. Relate posterior probability to real-world prevalence and false alarms.

## Laboratory 3B: Naive Bayes

### Problem
Classify breast-cancer observations using assumptions from probability theory.

### Implement
Compare `GaussianNB` with at least one representation suitable for `MultinomialNB` or `BernoulliNB`. Use 5-fold cross-validation and confusion matrices.

### Variations
- Change whether features are standardized or binarized.
- Use Laplace smoothing for a text variant.
- Compare feature-pruned and full feature sets.

### Interpret
Explain the naive conditional-independence assumption and why Gaussian, multinomial, and Bernoulli distributions suit different feature types.

## Laboratory 3C: K-nearest neighbors

### Problem
Classify observations using the labels of similar examples.

### Implement
Scale features, compare `k = 1, 3, 5, 11, 21`, and compare Euclidean and Manhattan distances.
""")
code(nb, """
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

distance_variations = [
    ("euclidean", 2),
    ("manhattan", 1),
]

for distance_name, power in distance_variations:
    for k in [1, 3, 5, 11, 21]:
        knn_variant = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k, p=power)
        )
        knn_variant.fit(X_train, y_train)
        print(distance_name, "k =", k,
              "test accuracy =", round(knn_variant.score(X_test, y_test), 3))
""")
md(nb, """
### Interpret
Explain the bias-variance effect of `k`, the sensitivity to feature units, majority-tie behavior, and the cost of predicting from all training rows.

**Practice variation:** use weighted voting (`weights="distance"`) and compare it with equal vote for each `k`.
""")
with open(NOTEBOOK_DIR / "unit_03_bayesian_instance.ipynb", "w") as f:
    json.dump(nb, f, indent=2)


# Unit 4
nb = new_notebook("Unit 4 - Unsupervised Learning and Dimensionality Reduction")
md(nb, """
## Learning objectives

- Explain clustering and semi-supervised learning.
- Apply K-means and hierarchical clustering.
- Compare distance functions.
- Interpret principal component analysis (PCA).

## 4.1 Clustering overview

Clustering finds groups from unlabeled inputs:

$$\\text{similar within a cluster} \\quad \\text{and} \\quad \\text{different across clusters}$$

```mermaid
flowchart LR
    A[Unlabeled features] --> B[Distance matrix]
    B --> C[K-means]
    B --> D[Hierarchical clustering]
    C --> E[Cluster labels]
    D --> E
```
""")
setup(nb)
md(nb, """
## 4.2 Distance functions

- Euclidean: $d(x,z)=\\sqrt{\\sum_j(x_j-z_j)^2}$
- Manhattan: $d(x,z)=\\sum_j|x_j-z_j|$

Euclidean is sensitive to scale. Always standardize mixed-unit features.

**Kaggle datasets**
- [Mall Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- [Iris](https://www.kaggle.com/datasets/uciml/iris) is a concise clustering and PCA example.
""")
code(nb, """
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

X_scaled = StandardScaler().fit_transform(X)
pd.DataFrame(X_scaled, columns=X.columns).head()
""")
md(nb, """
## 4.3 K-means

K-means minimizes within-cluster squared distance:

$$J=\\sum_{k=1}^{K}\\sum_{x_i\\in C_k}\\|x_i-\\mu_k\\|^2$$

The elbow method plots inertia for several $K$ values.
""")
code(nb, """
from sklearn.cluster import KMeans

inertias = []
K_range = range(1, 9)

for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.plot(list(K_range), inertias, marker="o")
plt.xlabel("Number of clusters K")
plt.ylabel("Inertia")
plt.title("Elbow plot")
plt.grid(alpha=0.3)
plt.show()

km = KMeans(n_clusters=3, n_init=10, random_state=42)
clusters = km.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap="viridis")
plt.xlabel("Standardized petal length")
plt.ylabel("Standardized sepal width")
plt.title("K-means clusters")
plt.show()
""")
md(nb, """
## 4.4 Hierarchical clustering

Hierarchical clustering builds a merge or split tree. A dendrogram shows which observations combine and at what distance.
""")
code(nb, """
from scipy.cluster.hierarchy import dendrogram, linkage

linked = linkage(X_scaled[:30], method="ward")
plt.figure(figsize=(10, 5))
dendrogram(linked)
plt.title("Hierarchical clustering dendrogram")
plt.xlabel("Observation")
plt.ylabel("Distance")
plt.show()
""")
md(nb, """
## 4.5 Semi-supervised and PCA

**Semi-supervised learning** combines a small labeled set with many unlabeled examples.

**PCA** creates orthogonal directions that maximize variance:

$$Z=XW$$

The first principal component explains the largest variance, the second explains the largest remaining variance, and so on.
""")
code(nb, """
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Explained variance ratio:",
      np.round(pca.explained_variance_ratio_, 3))
print("Total first two components:",
      pca.explained_variance_ratio_.sum())

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis", edgecolor="k")
plt.xlabel("Principal component 1")
plt.ylabel("Principal component 2")
plt.title("Iris PCA")
plt.grid(alpha=0.2)
plt.show()
""")
md(nb, """
## Practice questions

1. Why does K-means require scaling for customer age and annual income?
<details><summary>Hint</summary>Annual income has a much larger numeric range.</details>

2. K=1 gives high within-cluster distance or low within-cluster distance?
<details><summary>Answer</summary>As K increases, within-cluster distance generally decreases; K=1 is maximum because all points share one cluster.</details>

3. If a dendrogram has a large vertical jump, what might it indicate?
<details><summary>Hint</summary>The merged groups are far apart.</details>

4. PCA preserves distances exactly. True or false?
<details><summary>Answer</summary>False. PCA with fewer components can discard variance and information.</details>

5. Give an example of semi-supervised learning.
<details><summary>Answer</summary>Use 500 labeled X-ray reports and thousands of unlabeled reports to improve a classifier.</details>

**Mini-project:** segment Mall Customers by age, annual income, and spending score. Standardize features, compare K=2 through K=8 using elbow and silhouette score, then profile each final cluster.
 
## Laboratory 4A: K-means

### Problem
Discover hidden Iris or customer groups without using labels for training.

### Understand the data
Inspect feature units and correlations, standardize before distance calculations, and explain that cluster labels are arbitrary.

### Implement
Compare `K = 1` through `8`, an elbow plot, and silhouette scores. Fit the selected model and report cluster centers in original units.
""")
code(nb, """
from sklearn.metrics import silhouette_score

cluster_results = []
for k in range(2, 9):
    model = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = model.fit_predict(X_scaled)
    cluster_results.append({
        "K": k,
        "inertia": model.inertia_,
        "silhouette": silhouette_score(X_scaled, labels)
    })

display(pd.DataFrame(cluster_results))
""")
md(nb, """
### Variations
1. Use scaled and unscaled features.
2. Change `n_init` and random state.
3. Compare all features with a two-feature subset.
4. Compare Euclidean and Manhattan implementations.

### Interpret
Explain the cluster centers, elbow, silhouette score, and arbitrary label numbering. A cluster is a useful segmentation hypothesis, not automatically a natural class.

## Laboratory 4B: Hierarchical clustering

### Problem
Discover a nested cluster structure.

### Implement
Use standardized features and compare `single`, `complete`, `average`, and `ward` linkage. Select a cut height and display cluster memberships.

### Interpret
Explain one large vertical dendrogram jump, local merge decisions, sensitivity to noise/outliers, and differences across linkage methods.

## Laboratory 4C: Principal Component Analysis

### Problem
Compress correlated Iris or customer features while preserving as much variance as possible.

### Implement
Standardize features, fit PCA, print eigen variance ratios and loadings, then visualize the first two components. Repeat after keeping 95% of variance.
""")
code(nb, """
pca_full = PCA()
pca_full.fit(X_scaled)

cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
plt.plot(range(1, len(cumulative_variance)+1),
         cumulative_variance, marker="o")
plt.axhline(0.95, color="red", linestyle="--",
            label="95% variance")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA variance retained")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

loading_table = pd.DataFrame(
    pca_full.components_.T,
    index=X.columns,
    columns=[f"PC{i+1}" for i in range(pca_full.n_features_in_)]
)
display(loading_table.round(3))
""")
md(nb, """
### Interpret
Explain positive and negative loadings, variance loss, and whether components have a meaningful physical interpretation. Compare model or clustering quality before and after PCA.
""")
with open(NOTEBOOK_DIR / "unit_04_unsupervised.ipynb", "w") as f:
    json.dump(nb, f, indent=2)


# Unit 5
nb = new_notebook("Unit 5 - Performance Evaluation")
md(nb, """
## Learning objectives

- Interpret accuracy and the confusion matrix.
- Distinguish sensitivity, specificity, precision, recall, and ROC AUC.
- Quantify misclassification cost.
- Describe confidence intervals and bootstrap uncertainty.

## 5.1 Confusion matrix

```mermaid
flowchart TD
    A[Actual positive] --> B[True positive]
    A --> C[False negative]
    D[Actual negative] --> E[False positive]
    D --> F[True negative]
```

|  | Predicted positive | Predicted negative |
|---|---:|---:|
| Actual positive | TP | FN |
| Actual negative | FP | TN |

Formulas:

$$Accuracy=\\frac{TP+TN}{TP+TN+FP+FN}$$

$$Sensitivity=Recall=\\frac{TP}{TP+FN}$$

$$Specificity=\\frac{TN}{TN+FP}$$

$$Precision=\\frac{TP}{TP+FP}$$
""")
setup(nb)
code(nb, """
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score,
    roc_curve, auc, RocCurveDisplay
)

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.25,
    random_state=42, stratify=cancer.target
)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.title("Confusion matrix")
plt.show()

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
""")
md(nb, """
## 5.2 When each metric matters

- **Accuracy:** useful when classes are reasonably balanced.
- **Recall/sensitivity:** important when false negatives are dangerous.
- **Precision:** important when false positives are costly.
- **Specificity:** important for avoiding false alarms among negative cases.

**Example:** missing a malignant tumor (false negative) may be much more costly than an extra biopsy (false positive).
""")
code(nb, """
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

sensitivity = tp/(tp+fn)
specificity = tn/(tn+fp)
precision = tp/(tp+fp)

print("TP:", tp, "FP:", fp, "FN:", fn, "TN:", tn)
print("Sensitivity:", sensitivity)
print("Specificity:", specificity)
print("Precision:", precision)

cost_fp = 1
cost_fn = 5
misclassification_cost = fp*cost_fp + fn*cost_fn
print("Example cost (FP=1, FN=5):", misclassification_cost)
""")
md(nb, """
## 5.3 ROC curve

An ROC curve plots sensitivity (TPR) against false-positive rate:

$$TPR=\\frac{TP}{TP+FN}, \\qquad FPR=\\frac{FP}{FP+TN}$$

ROC AUC summarizes ranking performance across thresholds.
""")
code(nb, """
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc).plot()
plt.plot([0, 1], [0, 1], "k--", label="Chance")
plt.title("Receiver Operating Characteristic")
plt.legend()
plt.show()

print("ROC AUC:", roc_auc)
""")
md(nb, """
## 5.4 Confidence interval

A confidence interval gives a range of plausible values for a statistic. A 95% bootstrap interval can be approximated by resampling the test set:

1. Draw test indices with replacement.
2. Compute the statistic.
3. Repeat many times.
4. Use the 2.5th and 97.5th percentiles.
""")
code(nb, """
from sklearn.metrics import roc_auc_score

boot_scores = []
rng = np.random.default_rng(42)

for _ in range(1000):
    indices = rng.integers(0, len(y_test), len(y_test))
    if len(np.unique(y_test[indices])) < 2:
        continue
    boot_scores.append(roc_auc_score(y_test[indices], y_prob[indices]))

lower, upper = np.percentile(boot_scores, [2.5, 97.5])
print("Bootstrap 95% ROC-AUC interval:", (lower, upper))
""")
md(nb, """
## Kaggle and real-use datasets

- [Breast Cancer Wisconsin](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data): diagnosis and false-negative cost.
- [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): highly imbalanced fraud detection.
- [Churn Modelling](https://www.kaggle.com/datasets/shubh0799/churn-modelling): business cost of false predictions.

## Practice questions

1. With 95 TP, 5 FN, 30 FP, and 870 TN, calculate accuracy and recall.
<details><summary>Hint</summary>$Accuracy=(TP+TN)/N$, $Recall=TP/(TP+FN)$.</details>
<details><summary>Answer</summary>Accuracy=965/1000=96.5%; Recall=95/100=95%.</details>

2. Why can 99% accuracy be poor for fraud detection?
<details><summary>Hint</summary>Check class imbalance and class-specific recall.</details>
<details><summary>Answer</summary>A majority-class classifier can have high accuracy while detecting almost no fraud.</details>

3. If FN cost is 100 and FP cost is 2, how should the threshold move?
<details><summary>Hint</summary>Reduce missed positive cases.</details>
<details><summary>Answer</summary>Lower the threshold if clinically/business-wise acceptable, but evaluate false alarms.</details>

4. Can a point with FPR=0.2 and TPR=0.9 have an excellent confusion-matrix interpretation?  
<details><summary>Hint</summary>It depends on prevalence and costs.</details>

5. What does a 95% bootstrap confidence interval mean operationally?
<details><summary>Hint</summary>Describe uncertainty in repeated resamples, not certainty about an individual prediction.</details>

## Mini-project

Using a class-imbalanced Kaggle fraud dataset, compare thresholds 0.9, 0.5, and 0.1. Plot ROC and precision-recall curves, calculate confusion matrices, and explain the cost of each threshold.
 
## Laboratory 5A: Confusion matrix and cost

### Problem
Choose an operating threshold for breast-cancer or fraud screening when false negatives and false positives have unequal costs.

### Understand the data
Report class balance and define the positive class explicitly. Explain which error is more harmful in the real application.
""")
code(nb, """
thresholds = [0.9, 0.5, 0.3, 0.1]
cost_rows = []

for threshold in thresholds:
    predictions = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

    cost = fp*1 + fn*5
    cost_rows.append({
        "threshold": threshold,
        "TP": tp, "FP": fp,
        "FN": fn, "TN": tn,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "cost": cost
    })

display(pd.DataFrame(cost_rows).round(3))
""")
md(nb, """
### Interpret
Lower thresholds usually increase recall and false positives. Compare accuracy, precision, recall, specificity, and cost. Explain why a single metric may not represent the operational goal.

**Variations:** replace costs `FP=1, FN=5` with `1:1`, `1:10`, and `1:100`; repeat on a 90/10 class-imbalance split.

## Laboratory 5B: ROC and precision-recall

### Problem
Determine whether ranking or precision-recall is more useful for an imbalanced target.

### Implement
Plot both ROC and precision-recall curves. Calculate ROC AUC and average precision, then mark the same threshold on both curves.
""")
code(nb, """
from sklearn.metrics import precision_recall_curve, average_precision_score

precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)

plt.plot(recall, precision, marker="")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid(alpha=0.3)
plt.show()

print("ROC AUC:", round(roc_auc, 3))
print("Average precision:",
      round(average_precision_score(y_test, y_prob), 3))
""")
md(nb, """
### Interpret
ROC AUC can look optimistic on imbalanced data because true negatives are abundant. Precision-recall is often more informative for rare positives.

## Laboratory 5C: Bootstrap confidence interval

### Problem
Quantify uncertainty in a held-out ROC-AUC estimate.

### Implement
Resample test rows 1000 times, require both classes in each sample, calculate the metric, and report percentile interval and standard deviation.

### Variations
Repeat for test sizes `20%`, `30%`, and `40%`; compare ROC AUC with accuracy. Explain that the bootstrap samples come from the test set and do not represent a new population.

### Final interpretation
Recommend a threshold and metric using class balance, false-negative cost, false-positive cost, ROC/PR curves, and confidence interval width.
""")
with open(NOTEBOOK_DIR / "unit_05_evaluation.ipynb", "w") as f:
    json.dump(nb, f, indent=2)

