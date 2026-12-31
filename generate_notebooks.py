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

**Mini-project:** use the Kaggle Titanic or Breast Cancer dataset to compare Logistic Regression, Decision Tree, and SVM. Record preprocessing, cross-validation, and test metrics.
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
""")
with open(NOTEBOOK_DIR / "unit_05_evaluation.ipynb", "w") as f:
    json.dump(nb, f, indent=2)

