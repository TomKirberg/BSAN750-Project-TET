# ML Learning App

**ML Learning App** is a Streamlit app that guides students through a machine learning project step by step using one dataset. It is designed for students in an introductory course such as BSAN 750. Students explore data, prepare it, choose a problem type, fit suitable methods, and compare results. The app is purely analytical: it has no chatbot, external API, or API keys.

## Table of contents

- [Key features](#key-features)
- [Quick start](#quick-start-for-users)
- [How to use the app](#how-to-use-the-app)
- [Try it in 5 minutes](#try-it-in-5-minutes)
- [Using your own data](#using-your-own-data)
- [Methods and metrics](#methods-and-metrics)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [For developers](#for-developers)
- [Deployment](#deployment)
- [Limitations](#limitations)
- [Project and credits](#project-and-credits)

## Key features

- A guided workflow from data upload through model results, using the same dataset throughout.
- Explanations and “Learn” boxes on the working pages.
- Interactive controls for data preparation, splitting, and model settings.
- Data summaries, plots, regression diagnostics, and classification confusion matrices.
- A results page to compare registered models using train, validation, and test metrics.
- The available modeling pages adapt to the selected problem type; other methods remain visible but muted on Home.

## Quick start for users

### Online

Open the app here: [ML Learning App](https://bsan750-project-tet-hnafviyyn7aha8lohdsb4a.streamlit.app/).

### Windows (PowerShell)

Prerequisites: Python 3.10 or newer and Git. For fewer file-sync and locking issues, put the project in a folder outside OneDrive, Dropbox, or iCloud.

```powershell
git clone https://github.com/TomKirberg/BSAN750-Project-TET.git
Set-Location BSAN750-Project-TET
py -3 --version
py -3 -m venv .venv
# Alternative: python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Streamlit prints a local address in the terminal (normally `http://localhost:8501`). Open that address in your browser.

### macOS or Linux

Install Python 3.10 or newer and Git, then run:

```sh
git clone https://github.com/TomKirberg/BSAN750-Project-TET.git
cd BSAN750-Project-TET
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit in your browser.

## How to use the app

Start at **Home**. Choose a module with its **Open** link, or select **Start with Data Upload**. The top navigation groups pages under Data, Methods, and Results. The dataset status bar below the navigation shows the current dataset and, when selected, its problem type and target.

| Step and page | Purpose | What you do | What you see |
| --- | --- | --- | --- |
| 1 · Data Upload | Start a project with one dataset. | Upload a CSV or `.xlsx` workbook, or choose a built-in sample. | The loaded data summary and first rows. |
| 2 · Exploratory Analysis | Understand distributions and relationships before editing. | Choose **Numeric column** and **Histogram bins**; choose **Categorical column**; set **X axis**, **Y axis**, and **Color by (optional)**; choose **Numeric value for grouped boxplot** and **Group by category**; set **Correlation method** and **Strong-correlation threshold (absolute r)**. | **Histogram**, **Boxplot: [column]**, **Most common categories**, scatterplot, grouped boxplot, correlation heatmap, strong-correlation table, **Outlier overview**, and (when a target is set) **Class balance**, **Target distribution**, or **Feature correlation with target**. |
| 3 · Data Cleaning & Inspection | Review and prepare the working copy. | Inspect types and missingness; preview a type change, missing-value action, duplicate/column removal, or one-hot encoding before applying it. | Before/after previews, inspection summaries, and a cleaning log. The original raw dataset is retained for reset. |
| 4 · Problem Description & Split | Define the analysis and prepare data for methods. | Choose **Problem type**, **Target** (except clustering), and **Features**. For supervised tasks set **Validation proportion (%)**, **Test proportion (%)**, **Random seed**, and optionally **Stratify classification split**, then select **Create split**. For clustering select **Save clustering setup**. | Validation messages, split sizes and target summaries, or confirmation that clustering needs no split. Eligible categorical predictors are one-hot encoded automatically (rule below). |
| 5 · Linear Regression | Model a numeric outcome. | Set **Include an intercept** and **Confidence level**, then select **Fit model**. | **Model summary**, **Performance by sample**, **Coefficients and confidence intervals**, and **Variance inflation factors (VIF)** tables; **Actual versus predicted (test set)**, **Residuals versus fitted (training set)**, **Q-Q plot of training residuals**, and **Training residuals** plots. |
| 6 · Logistic Regression | Model a categorical outcome. | For binary classification, choose **Positive class**, set **Probability cutoff**, and optionally configure **Use false-positive and false-negative costs**; select **Fit model**. | Model summary, coefficient and performance tables, train/validation/test confusion matrices. For binary classification, the page also shows a **Test ROC curve** and **Test precision-recall curve** with test average precision. |
| 7 · k-Nearest Neighbors | Predict from nearby observations. | Set **Number of neighbors (k)**, **Distance metric**, **Neighbor weights**, and **Standardize features**; for binary metrics, choose **Positive class for binary metrics**; select **Fit model**. | Performance-by-sample table and **k versus performance** chart; classification shows train/validation/test confusion matrices, while regression shows actual-versus-predicted and residual scatterplots for each available sample. |
| 8 · K-Means Clustering | Find groups without a target label. | Set **Number of clusters (k)**, **Standardize features**, **Random seed**, **n_init (initializations)**, and optional reference label; select **Fit clusters**. | Inertia and silhouette summary, **Cluster sizes**, **Cluster centers in original units**, **Feature means by cluster**, **Elbow plot: inertia by k**, **Silhouette score by k**, a cluster scatterplot, and (if selected) **Clusters versus reference labels** table. |
| 9 · Model Comparison & Results | Review registered results together. | Choose **Metric to compare** and expand model details. | Dataset/problem/split context, shared metrics table and grouped chart, model details (including confusion matrices for classification), workflow checklist, comparison limits, and **Download comparison as CSV**. |

The Home page has tiles for all modules. Methods that do not support the selected problem type appear muted and cannot be opened. The availability is:

| Module | Regression | Classification | Clustering |
| --- | :---: | :---: | :---: |
| Data Upload, Exploratory Analysis, Data Cleaning & Inspection, Problem Description & Split | ✓ | ✓ | ✓ |
| Linear Regression | ✓ | — | — |
| Logistic Regression | — | ✓ | — |
| k-Nearest Neighbors | ✓ | ✓ | — |
| K-Means Clustering | — | — | ✓ |
| Model Comparison & Results | ✓ | ✓ | ✓ |

## Try it in 5 minutes

1. **Iris classification:** On **Data Upload**, choose **Iris** under **Sample dataset** and select **Load sample dataset**. In **Problem Description & Split**, choose `classification`, set target to `species`, and use the four numeric Iris measurements as features (they are selected by default). Create the split, then open **Logistic Regression** or **k-Nearest Neighbors** and fit a model. Expect class predictions for setosa, versicolor, and virginica, with a confusion matrix and scores.
2. **Diabetes regression:** Load **Diabetes**. Choose `regression`, target `target`, and the numeric feature columns, then create the split and fit **Linear Regression** or regression k-NN. Expect continuous predictions and regression metrics such as RMSE, MAE, and R².
3. **Iris clustering:** Load **Iris**, choose `clustering` in **Problem Description & Split**, and use the four numeric measurements as features. Select **Save clustering setup**, then open **K-Means Clustering**. Expect cluster assignments and cluster summaries; there is no target or train/validation/test split for this workflow.

## Using your own data

The upload page accepts CSV (`.csv`) and Excel (`.xlsx`) files. CSV reading detects comma or semicolon separators, supports decimal commas, and tries UTF-8, UTF-8 with BOM, and Latin-1 encodings. Excel files are read as workbooks. The first row is treated as the column header. The page reports the detected file type, delimiter, and encoding for uploads.

The repository does not set a project-specific upload-size setting, so practical limits depend on Streamlit and the computer or hosting service. For a responsive experience, start with a manageable dataset. Some exploratory plots sample up to 5,000 rows for display.

In **Problem Description & Split**, select the outcome column as **Target** for regression or classification, then choose **Features**. For clustering, choose features only. Classification targets can be text labels; the app preserves those labels. Step 4 excludes the selected target from automatic encoding. Let *n* be the number of rows; the cardinality threshold is `min(50, max(2, floor(sqrt(n))))`. Predictor columns already typed as `category` are one-hot encoded regardless of cardinality. Predictor columns typed `object` or `string` are encoded only when they have at least one non-missing value, their number of distinct non-missing values is at or below that threshold, and fewer than 95% of their non-missing values parse as numbers. In **Data Cleaning & Inspection**, you can also use **One-hot encode** or **Change column type**.

Handle missing values in **Data Cleaning & Inspection** before splitting. If a selected feature is still not numeric or has missing values, Step 4 shows a specific validation message, for example: “Feature column 'name' is not numeric. Convert it to numeric or encode it in step 3 before splitting.” A text regression target must be converted to numeric; a text classification target is valid. Inspect the preview before applying a cleaning action.

Uploaded and sample data are kept in Streamlit session state; the app does not save datasets to an application database or persistent storage. A hosted service still processes the upload on its server for the active session, so do not upload sensitive or personal data to a hosted version.

## Methods and metrics

**Linear Regression** models a numeric target from selected features. Its page shows coefficient estimates and model summaries, prediction metrics, and diagnostic plots to help assess fit and residual behavior.

**Logistic Regression** predicts class labels. The page supports binary and multiclass classification and presents classification metrics, class-specific results where applicable, and confusion-matrix/diagnostic information.

**k-Nearest Neighbors (k-NN)** predicts from the closest training observations. It supports regression and classification; its settings include the number of neighbors, distance metric, neighbor weights, and feature standardization.

**K-Means** groups observations when there is no target column. Its page shows cluster assignments and summaries, with inertia and silhouette measures to help inspect a chosen clustering.

**Model Comparison & Results** compares models registered for the current problem type. It shows available shared metrics across train, validation, and test samples, model details, and a CSV download. Use validation results to compare choices; keep the test set for a final check.

| Term | Meaning |
| --- | --- |
| Accuracy | Fraction of predictions that match the true labels. |
| Precision | Of the cases predicted positive (binary) or assigned to a class, the fraction that is correct; multiclass values are macro averages. |
| Recall | Of the true positive cases (binary) or members of a class, the fraction found; multiclass values are macro averages. |
| F1 | Harmonic mean of precision and recall; multiclass values are macro averages. |
| ROC AUC | How well a score ranks positive above negative cases in binary classification; it is available when the sample contains both classes. |
| Log loss | Penalizes probability predictions that assign low probability to the true class. |
| Confusion matrix | Counts actual classes by predicted classes; diagonal counts are correct predictions and off-diagonal counts are confusions. |
| RMSE | Square root of mean squared prediction error; larger errors receive more weight. |
| MAE | Average absolute prediction error, in the target's units. |
| R² | Proportion of target variation explained relative to predicting its mean; it can be negative. |
| Inertia | Within-cluster sum of squared distances to cluster centers; it always decreases or stays the same as the number of clusters grows, so use the elbow plot to choose a useful k rather than selecting the minimum inertia. |
| Silhouette | Measure of how separated and internally cohesive clusters are; values nearer 1 indicate clearer separation. |

The app creates the train/validation/test split before model fitting. Where standardization is used, it is fitted on training data only and then applied to held-out data. The test set is a final check, not a tool for choosing settings.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| “Unsupported file type. Please upload a CSV or .xlsx file.” | Save the data as `.csv` or `.xlsx` and upload it again. |
| “We could not read this CSV. Check its encoding, separator, and contents.” | Check that the file is a valid table with a header row and supported encoding/separator. |
| “We could not read this Excel file. Please check that it is a valid .xlsx workbook.” | Open and resave the workbook as a valid `.xlsx` file. |
| “Feature column 'name' contains missing values. Handle them in step 3 before splitting.” | Use **Handle missing values** in **Data Cleaning & Inspection**, preview, and apply a suitable action. |
| “Feature column 'name' is not numeric. Convert it to numeric or encode it in step 3 before splitting.” | Change its type or encode the categorical feature in Step 3; then return to Step 4. Categorical predictors with supported low cardinality are also encoded automatically. |
| “Regression target column 'name' is not numeric. Convert it to numeric in step 3 before splitting.” | Convert the regression outcome to numeric in Step 3, or choose the appropriate problem type if the outcome is a class label. |
| Only shared data pages appear in the top navigation before choosing a task. | Choose `regression`, `classification`, or `clustering` in **Problem Description & Split**. Methods for other types remain muted on Home. |
| `pip install` reports a package or Python compatibility error. | Confirm Python is 3.10 or newer, activate/use the project's `.venv`, and run the install command from the repository folder. If the error persists, share the complete terminal output with the project team. |
| Streamlit says port 8501 is already in use. | Stop the other local Streamlit process, or start this app on another port with `.venv\Scripts\python -m streamlit run app.py --server.port 8502`. |

## Project structure

```text
.
├── app.py                         # Streamlit entry point and top navigation
├── app_pages/                     # User-facing workflow pages
├── src/                           # Shared state, data, model, metrics, and UI helpers
├── tests/                         # Unit, page-flow, and static-check tests
├── .streamlit/config.toml         # Streamlit theme and toolbar settings
├── requirements.txt               # Python dependencies
├── AGENTS.md                      # Contributor and agent conventions
└── README.md                      # Project guide
```

## For developers

### Architecture

`app.py` initializes the app and builds grouped navigation from `src/registry.py`. Pages in `app_pages/` provide Streamlit interfaces and use shared state and UI helpers. `src/state.py` manages the active dataset, problem setup, split, cleaning log, and session state. Method calculations live in `src/`; `src/results.py` defines the `ModelResult` record and session registry. Methods share metric functions in `src/metrics.py`; `src/formatting.py` provides display formatting.

### Add a module

1. Add a page file under `app_pages/` and a matching entry in `src/registry.py` with its step, title, page path, supported problem types, status, description, and group.
2. Use the shared layout and explanation helpers from `src/ui.py`, and shared dataset and split helpers from `src/state.py`.
3. Put reusable model logic in a Streamlit-free helper under `src/`. Use `classification_metrics` or `regression_metrics` from `src/metrics.py` for train, validation, and test so results remain comparable.
4. Register outcomes as `ModelResult` objects with `src/results.py`; use shared formatting helpers for displayed values.
5. Add tests for the helper and page workflow. Follow [AGENTS.md](AGENTS.md) for the project conventions.

### Checks and team workflow

From the repository root, run:

```powershell
.venv\Scripts\python -m pyflakes app.py app_pages src tests
.venv\Scripts\python -m pytest -q --tb=line
```

Work on your own task branch: pull the latest `main` before starting, make focused changes, and open a pull request for review. Never work directly on `main`. Coordinate commits and pushes with the team leader. Do not add secrets, datasets, or `.venv` to Git; never push from an agent workflow.

The visual theme is defined in `src/theme.py` and mirrored in `.streamlit/config.toml`. The interface uses the University of Kansas color palette without official logos, marks, or mascot images.

## Deployment

**[To be completed after deployment.]** For Streamlit Community Cloud, configure `app.py` as the main file, install dependencies from `requirements.txt`, and select Python 3.12 in the app settings. The app can be set to private. Live URL: **[link to the live app, added after deployment]**.

## Limitations

- Supervised methods use one train/validation/test split; results can vary, especially with a small test set.
- The app does not automatically search a grid of hyperparameters. Try settings manually and use validation results to compare them.
- Test scores are reserved for the final check and should not determine model selection.
- Clustering is handled without a target or train/validation/test split.
- The app is analytical: it has no chatbot or external API integration.

## Project and credits

This learning project is for **BSAN 750**. Team: **Tyler, Evan, Tom**. The interface uses University of Kansas colors as a design palette and does not use official KU logos or marks. **[Add course lab notebook attribution here if code or ideas were adapted from the notebooks.]**
