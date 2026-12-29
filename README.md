# 💜 Income Classification Using LightGBM

**Author:** Adrija Kundu
**Course:** Computer Science and Engineering (CSE), 5th Semester
**Project type:** Supervised machine learning, binary classification

---

## 📌 Overview
This project predicts whether a person earns **more than $50,000 a year** using demographic, educational and employment details from the U.S. Census *Adult* data. It covers data checking, in-depth analysis, model building, tuning, explanation of predictions and a fairness check.

## 🎯 Problem Statement
Given a person's age, education, occupation, marital status, working hours, capital gain and other attributes, classify their income as:

| Class | Label | Meaning |
|---|---|---|
| 0 | `<=50K` | $50,000 or less |
| 1 | `>50K` | More than $50,000 |

**Objectives**
- Understand which factors are linked with higher income.
- Build and tune a LightGBM classifier.
- Evaluate it properly on imbalanced, unseen data.
- Explain its predictions with SHAP.
- Compare its performance for men and women.

## 📁 Repository Structure
```text
income-classification-lightgbm/
├── Income_Classification_LightGBM_Adrija_Kundu.ipynb   # Code, graphs and interpretations
├── data.csv                                            # Dataset
└── README.md                                           # Project documentation
```

## 🔄 Workflow
```mermaid
flowchart TD
    A[Load data.csv] --> B[Audit data and remove duplicates]
    B --> C[Fill missing values as Unknown]
    C --> D[Exploratory data analysis]
    D --> E[Stratified train-test split 80:20]
    E --> F[Compare feature sets with 5-fold CV]
    F --> G[Baseline LightGBM]
    G --> H[Random Search CV]
    H --> I[Grid Search CV]
    I --> J[Choose threshold on training data]
    J --> K[Final test evaluation]
    K --> L[SHAP, error and fairness analysis]
```

## 🗂️ Dataset
32,561 rows and 14 columns. After removing 24 exact duplicates, 32,537 rows remain.

| Column | Type | Description |
|---|---|---|
| Age | Numerical | Age in years |
| Workclass | Categorical | Type of employer |
| fnlwgt | Numerical | Census weight of the row |
| Education | Categorical | Highest education level |
| Education-Num | Numerical | Education level as an ordered number |
| Marital Status | Categorical | Marital status |
| Occupation | Categorical | Type of job |
| Relationship | Categorical | Role in the household |
| Sex | Categorical | Recorded sex |
| Capital Gain | Numerical | Investment gains |
| Capital Loss | Numerical | Investment losses |
| Hours per week | Numerical | Weekly working hours |
| Country | Categorical | Country of origin |
| Income | **Target** | `<=50K` (75.9%) or `>50K` (24.1%) |

Missing values: `Workclass` (5.64%), `Occupation` (5.66%) and `Country` (1.79%).

## 🛠️ Tech Stack
| Purpose | Libraries |
|---|---|
| Data handling | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Modelling | lightgbm, scikit-learn |
| Statistics | scipy |
| Explainability | shap |
| Environment | Jupyter Notebook or Google Colab |

## ⚙️ Methodology
- **Preprocessing:** LightGBM's native categorical handling. `fnlwgt` and the text `Education` column are dropped, leaving 11 features.
- **Feature selection:** four feature sets were compared. Their differences were very small, so the simplest strong one was chosen.
- **Validation:** stratified 5-fold cross-validation on the training data.
- **Tuning:** 25 random combinations, followed by a focused grid search.
- **Threshold:** 0.38, chosen for the best F1 on out-of-fold training predictions.

## 📊 Results
**Cross-validation ROC-AUC**

| Model | ROC-AUC |
|---|---|
| Baseline | 0.9269 |
| Random Search | 0.9274 |
| Grid Search | 0.9275 |

**Test set (6,508 rows)**

| Metric | Threshold 0.50 | Threshold 0.38 |
|---|---|---|
| Accuracy | 0.877 | 0.870 |
| Precision (>50K) | 0.786 | 0.705 |
| Recall (>50K) | 0.672 | 0.795 |
| F1 (>50K) | 0.725 | 0.747 |

Test ROC-AUC is **0.933** and PR-AUC is **0.842**.

## 🔍 Key Insights
- Age, marital status, relationship, capital gain, education, working hours and occupation matter most.
- Income rate rises with age until about 45 to 55, then falls.
- Tuning added very little. Changing the threshold had a much bigger practical effect.
- ROC-AUC must be computed from probabilities. From 0/1 predictions, the same model shows only about 0.81.

## ⚖️ Fairness and Limitations
- At threshold 0.38, recall is 0.73 for women and 0.81 for men. The false positive rate is 0.03 for women and 0.15 for men.
- Removing the `Sex` column does not remove the gap in predictions, because other features carry similar information.
- The census data is old, and the findings show associations, not causes.
- This is a learning project and should not be used to make decisions about real people.

## ▶️ How to Run
1. Keep the notebook and `data.csv` in the same folder.
2. Install the libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn scipy lightgbm shap jupyter
   ```
3. Open the notebook and choose **Run All**.

In Google Colab, upload `data.csv` before running. A full run took about 4 minutes on a single CPU core. Results may differ slightly with other library versions.

## 🚀 Future Scope
- Compare with XGBoost, CatBoost and logistic regression.
- Use nested cross-validation.
- Try fairness methods such as reweighting.
- Deploy a small demo app.

---
✨ *Created by **Adrija Kundu**, CSE, 5th Semester*
