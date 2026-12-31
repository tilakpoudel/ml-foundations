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

Use the following structure for every lab. Students should comment their code, explain choices in Markdown, and interpret every table or figure.

1. **Problem:** state the prediction or discovery objective.
2. **Dataset understanding:** describe target, features, units, class balance, missing values, and likely bias.
3. **Why this algorithm:** explain its assumptions and expected suitability.
4. **Implementation:** prepare data, split or cross-validation, fit, predict, and evaluate.
5. **Interpretation:** explain the metric, boundary, cluster, coefficient, or probability.
6. **Variations:** change at least one parameter or design choice.
7. **Conclusion:** choose the best variation and justify it using evidence.

### Unit 1 Lab A: Model complexity and generalization

**Problem:** distinguish an underfitting, good-fit, or overfitting model while evaluating breast-cancer diagnosis.

**Dataset understanding:** inspect shape, class balance, missing values, feature ranges, and whether `1 = benign`.

**Implementation:**
1. Split into 60% train, 20% validation, and 20% test with stratification.
2. Fit simple and complex logistic-regression pipelines.
3. Compare validation accuracy and learning curves.
4. Select one setting using validation data only.
5. Test the selected setting once.

**Variations:** C values (`0.01`, `0.1`, `1`, `10`), polynomial degrees (`1`, `2`), 5-fold versus 10-fold cross-validation, and 70/15/15 versus 60/20/20 splits.

**Interpretation:** report the generalization gap, diagnose bias/variance, and explain whether more data may help.

### Unit 1 Lab B: Learning curve experiment

**Problem:** determine whether collecting more data is likely to improve a given model.

**Implementation:** create learning curves for a baseline and a more flexible model. Plot mean train and validation accuracy from at least five folds.

**Interpretation:** high training and validation error indicates bias; high training/validation gap indicates variance; converging curves indicate limited model-capacity benefit.

### Unit 1 Lab C: House-price prediction

**Problem:** predict a continuous median house value from property and location features.

**Dataset understanding:**
1. Inspect target units and target distribution.
2. Explain each selected feature in terms of location, size, age, or quality.
3. Count missing values and duplicate observations.
4. Identify outliers and explain whether they represent possible data errors or legitimate expensive properties.
5. Use the California Housing dataset or the Kaggle House Prices dataset.

**Implementation:**
1. Create reproducible 60/20/20 train-validation-test splits.
2. Fit a mean-value baseline.
3. Fit a standardized linear regression model.
4. Try degree-1 and degree-2 polynomial features using a selected subset.
5. Report validation MAE, RMSE, R-squared, actual-versus-predicted plots, and residual plots.

**Variations:**
- Compare full features with location-only features.
- Test a 70/15/15 split.
- Use 5-fold cross-validation.
- Predict logarithmic house price.
- Compare RMSE and MAE because they penalize errors differently.

**Interpretation:**
- Explain whether linear regression underfits or uses nonlinear features.
- Explain positive or negative residual patterns.
- Identify high-error property groups.
- Compare the model with the mean baseline.
- Refit after model selection and test only once.

**Expected output:** data summary, split sizes, baseline table, validation metric table, actual-versus-predicted figure, residual figure, and final test metrics.

### Unit 2 Lab A: Linear and polynomial regression

**Problem:** predict diabetes disease progression from physical and laboratory measurements.

**Dataset understanding:** inspect target distribution, feature scales, correlations, outliers, and missing values.

**Implementation:**
1. Fit baseline mean and linear-regression models.
2. Report RMSE, MAE, and R-squared.
3. Compare unscaled and standardized inputs.
4. Test polynomial degrees `1`, `2`, and `3` using validation or cross-validation.
5. Plot actual versus predicted values and residuals.

**Interpretation:** explain coefficient sign and size cautiously in original versus standardized units; diagnose heteroscedastic residual patterns or overfitting.

### Unit 2 Lab B: Perceptron with decision boundaries

**Problem:** classify breast-cancer observations using only two features.

**Implementation:** select two correlated or visually separable features, scale them, fit `Perceptron`, and plot the 2D boundary.

**Variations:** use different feature pairs, epochs, learning rates, random seeds, and `SGDClassifier(loss="perceptron")` settings.

**Interpretation:** identify points near the boundary, explain missed classes, and discuss why linear models may fail on nonlinear patterns.

### Unit 2 Lab C: Decision tree

**Problem:** classify breast cancer and explain a prediction through a human-readable rule path.

**Implementation:** vary `max_depth` (`1`, `2`, `4`, `None`), `criterion` (`gini`, `entropy`), and `min_samples_leaf`. Cross-validate each variation and plot the selected tree.

**Interpretation:** inspect feature importance and a single prediction path. Explain which rule changes with depth and why a deep tree can become unstable.

### Unit 2 Lab D: Support Vector Machine

**Problem:** create a maximum-margin breast-cancer classifier.

**Implementation:** compare linear, polynomial, and RBF kernels with a scaled feature pipeline. Tune `C` and `gamma` using validation or grid search.

**Variations:** `C = 0.1, 1, 10`, polynomial degrees `2, 3`, RBF gammas `0.01, 0.1, 1`.

**Interpretation:** explain support vectors, margin, sensitivity to scaling, and overfitting/underfitting caused by kernel parameters.

### Unit 3 Lab A: Bayes rule and posterior probability

**Problem:** calculate whether a positive medical or spam test should change a prior belief.

**Implementation:** hand-calculate a two-state posterior, then implement the same equation in Python. Repeat with prevalence `1%`, `10%`, and `50%`.

**Interpretation:** explain the low-prevalence effect and why sensitivity/specificity alone do not determine posterior probability.

### Unit 3 Lab B: Naive Bayes

**Problem:** classify breast-cancer observations or SMS spam.

**Implementation:** compare `GaussianNB`, `MultinomialNB`, and `BernoulliNB` on an appropriate representation. Use 5-fold cross-validation and confusion matrices.

**Interpretation:** explain the conditional-independence assumption and why text counts or binary features suit a particular variant.

### Unit 3 Lab C: K-nearest neighbors

**Problem:** classify observations using local similarity.

**Implementation:** scale features and compare `k = 1, 3, 5, 11, 21`. Compare Euclidean and Manhattan distance.

**Variations:** weighted voting, unweighted voting, feature subsets, and different train/test splits.

**Interpretation:** explain the bias-variance effect of `k`, neighborhood ties, feature-scaling sensitivity, and prediction cost.

### Unit 4 Lab A: K-means clustering

**Problem:** discover customer or iris groups without using labels in training.

**Implementation:** standardize features, compare `K = 1` through `8`, plot elbow and silhouette scores, fit the selected model, and profile every cluster.

**Variations:** Euclidean versus Manhattan-style implementations, `n_init`, random state, feature subsets, and scales with and without standardization.

**Interpretation:** explain cluster centers and silhouette values. Do not interpret clustering as proof of a real category.

### Unit 4 Lab B: Hierarchical clustering

**Problem:** discover a nested grouping structure and explain merge behavior.

**Implementation:** standardize features, compare `single`, `complete`, `average`, and `ward` linkage, and draw dendrograms.

**Interpretation:** identify large vertical jumps and explain why agglomeration method changes the resulting groups.

### Unit 4 Lab C: PCA

**Problem:** reduce Iris or customer feature dimensions while preserving variance.

**Implementation:** standardize data, fit PCA, plot explained variance and cumulative variance, and visualize the first two components.

**Variations:** keep 2, 3, and 95% of variance. Compare classifiers or cluster quality before and after reduction.

**Interpretation:** explain loadings, component direction, variance preserved, and possible information loss.

### Unit 5 Lab A: Confusion matrix and cost

**Problem:** evaluate a breast-cancer or fraud classifier when false negatives and false positives have unequal costs.

**Implementation:** calculate the confusion matrix, accuracy, sensitivity, specificity, precision, recall, and a user-defined cost.

**Variations:** cost ratios `1:1`, `5:1`, `10:1`, and thresholds `0.9`, `0.5`, `0.3`, `0.1`.

**Interpretation:** explain which metric is relevant, how threshold changes create trade-offs, and why accuracy can mislead with imbalance.

### Unit 5 Lab B: ROC and precision-recall

**Problem:** choose a classifier threshold under ranking and class-imbalance conditions.

**Implementation:** plot ROC and precision-recall curves, report ROC AUC and average precision, and compare at least three thresholds.

**Interpretation:** explain a curve point in terms of false-positive and true-positive rates. Recommend precision-recall for highly imbalanced data.

### Unit 5 Lab C: Confidence interval

**Problem:** quantify uncertainty in a held-out metric.

**Implementation:** perform 1000 bootstrap resamples on test predictions, calculate ROC AUC or accuracy, and report the 2.5th and 97.5th percentiles.

**Interpretation:** distinguish population uncertainty from a confidence interval for an individual prediction. Repeat with different test sizes.

### Lab report template

Use these sections in every lab report:

1. **Objective**
2. **Dataset and features**
3. **Preprocessing**
4. **Method and formulas**
5. **Results: figures and tables**
6. **Discussion**
7. **Conclusion and future improvement**


