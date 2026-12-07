# ML Algorithms and Classification Pipeline

A compact portfolio of machine learning work, from linear regression implemented from scratch through exploratory analysis, feature preprocessing, feature selection, and supervised classification.

## Modules

- `01_linear_regression_from_scratch/`: gradient-descent training, prediction, error metrics, visualization, and sample data.
- `02_preprocessing_eda/`: histograms, correlation, feature scatter plots, standardization, normalization, and train/validation splitting.
- `03_feature_selection_classification/`: confusion matrices, heatmaps, PCA variance analysis, feature selection, decision trees, random forests, KNN, hyperparameter search, and voting classifiers.
- `data/`: small Knight dataset CSVs used by the preprocessing and classification examples.
- `images/`: selected plots from the analyses.

## Setup and use

Install dependencies with `python -m pip install -r requirements.txt`. Run scripts from their module directories. The linear regression scripts use `data.csv` and write learned parameters to `thetas.csv`. Preprocessing and classification examples use the CSV files in `data/`; some scripts accept input paths on the command line. Use paths such as `../data/train_knight.csv` when running `split.py` from `02_preprocessing_eda/`.

## Selected results

Standardized features:

![Standardized data plots](images/standardized_data_plots.png)

Normalized features:

![Normalized data plots](images/normalized_data_plots.png)

Feature correlation:

![Correlation heatmap](images/correlation_heatmap.png)

Cumulative explained variance:

![Cumulative explained variance](images/cumulative_explained_variance.png)

Confusion matrix:

![Classification confusion matrix](images/confusion_matrix.png)

Decision tree:

![Decision tree visualization](images/decision_tree.png)

KNN accuracy by configuration:

![KNN accuracy plot](images/knn_accuracy_plot.png)
