# DSA-Task4-Insurance-Claim
# Task 4 — Predicting Insurance Claim Amounts (as 2nd task)

**Data Science & Analytics Internship — DevelopersHub Corporation**

## 🎯 Task Objective
Estimate the medical insurance claim amount (`charges`) based on a person's attributes using a
regression model, and understand which factors drive cost the most. Dataset: **Medical Cost
Personal Dataset** (1,338 records, 7 columns).

## 🛠️ Approach
1. **Data loading & inspection** — loaded the CSV with `pandas`; reviewed structure and summary
   statistics.
2. **Data cleaning & preparation** — checked missing values and duplicates; encoded categorical
   features (`sex`, `smoker` as binary; `region` one-hot encoded).
3. **Exploratory Data Analysis (EDA)** — distribution of charges, charges by smoking status,
   age vs charges, BMI vs charges, and a correlation heatmap.
4. **Model training & testing** — 80/20 train-test split, trained a **Linear Regression** model
   with `scikit-learn`.
5. **Evaluation** — MAE, RMSE, R², an actual-vs-predicted plot, and coefficient analysis.

## 📊 Results & Insights
- **Smoking** is by far the strongest driver of charges, amplified by high BMI — smokers with
  high BMI form a distinct high-cost cluster.
- **Age** and **BMI** both increase charges.
- Model performance: **R² ≈ 0.81**, **MAE ≈ 4,177**, **RMSE ≈ 5,956**.
- Charges are right-skewed with a non-linear smoker/BMI interaction, so a log-transform or a
  tree-based model would likely improve accuracy.

## 📂 Files
```
Task4_Insurance_Regression.ipynb   # Fully executed notebook
insurance.csv                      # Dataset
```

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Task4_Insurance_Regression.ipynb
```
Keep `insurance.csv` in the same folder as the notebook.

## 🧰 Tech Stack
Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Jupyter Notebook
