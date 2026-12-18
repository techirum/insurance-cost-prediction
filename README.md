# 🏥 Insurance Cost Prediction

Predicting yearly medical insurance charges from a person's profile, and explaining **what drives the cost**.

The key finding: **obesity raises costs only for smokers.** A plain linear model can't capture that, so I engineered an interaction feature. It cut the average error by **40%** and raised R² from **0.72 to 0.85** (cross-validated). The final model scores **R² = 0.92** on a held-out test set.

---

## 📌 Problem

| | |
|---|---|
| **Goal** | Predict `charges` (yearly medical cost, USD) and explain the drivers |
| **Type** | Supervised learning: regression |
| **Data** | [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Kaggle): 1,338 people × 7 columns |
| **Features** | `age`, `sex`, `bmi`, `children`, `smoker`, `region` |
| **Metrics** | MAE (average $ error), RMSE (penalises large misses), R² |

---

## 🔎 Key EDA findings

1. **Charges are right-skewed** (mean $13,270 vs median $9,382, skewness 1.52): a few people are very expensive.
2. **Smoking is the strongest driver**: smokers cost several times more than non-smokers.
3. **Smoking × BMI interaction**: for non-smokers, BMI barely matters. For smokers, charges **jump at BMI 30** (≈$15–30k below, ≈$35–50k above).
4. **Age adds cost steadily** in three separate bands, explained mostly by smoking and BMI.

![Interaction plots](reports/figures/interactions.png)

---

## ⚙️ Approach

```
Raw data → Remove duplicate → Stratified 80/20 split → Feature engineering → One-hot encoding → Model → 5-fold CV → Final test (once)
```

- **Leakage-safe:** all preprocessing lives inside a scikit-learn `Pipeline`, so each CV fold fits its own encoder. The test set was used **once**, at the end.
- **Stratified split** on `smoker` (20.5% in both train and test), because smoking is the dominant driver.
- **Engineered features** (`src/features.py`):
  - `obese`: BMI ≥ 30
  - `smoker_obese`: smoker AND obese (the interaction)
  - `age_sq`: age², because costs accelerate with age
- **Ablation study:** features added one at a time on identical CV folds, so each one's contribution is measured separately.
- **Model selection rule, set before testing:** choose a more complex model only if it beats the linear model by more than one CV standard deviation.

---

## 📊 Results

### Cross-validation (5-fold, training set)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy (predict mean) | 9,155 | 12,098 | −0.02 |
| Linear, raw features | 4,393 | 6,297 | 0.72 |
| + `obese` | 4,426 | 6,228 | 0.73 |
| + `smoker_obese` | **2,694** | **4,715** | **0.84** |
| + `age_sq` → **final model** | **2,649** | **4,662** | **0.85** |
| Random Forest, raw features | 2,785 | 4,829 | 0.83 |
| Gradient Boosting, raw features | 2,818 | 4,857 | 0.83 |
| Linear (engineered), log target | 4,273 | 8,483 | 0.50 |

**What the ablation shows:**
- `obese` on its own adds nothing. `smoker_obese` gives almost all of the improvement (**MAE −39%**). Obesity matters only in combination with smoking.
- `age_sq` gives a small gain that is within fold-to-fold noise (RMSE std ≈ 670). I kept it because the age curve is visible in the data, but the gain is marginal.
- **Tree models on raw features nearly matched the engineered linear model**, which suggests they found the same interaction automatically. The linear model was kept because it is **as accurate and explainable in dollars**.
- **A log-transformed target made things worse.** The cost effects in this data are *additive* dollar jumps, not *multiplicative* percentages, and back-transforming biases predictions low.

### Final held-out test set (268 people)

| | MAE | RMSE | R² |
|---|---:|---:|---:|
| CV (train) | 2,649 | 4,662 | 0.85 |
| **Test** | **2,133** | **3,440** | **0.92** |

The test scores are better than CV, most likely because this split has fewer of the hard-to-predict outliers. **The CV estimate (MAE ≈ $2.6k) is the more reliable expectation.**

### Error by segment (test set)

| Segment | People | Avg charges | MAE | Median AE |
|---|---:|---:|---:|---:|
| Non-smoker, BMI < 30 | 116 | 7,357 | 2,073 | 1,640 |
| Non-smoker, obese | 97 | 8,618 | 2,121 | 1,496 |
| Smoker, BMI < 30 | 25 | 22,233 | 2,599 | 1,012 |
| Smoker, obese | 30 | 41,050 | 2,017 | 1,783 |

Dollar errors are similar across segments, but **relative** error is highest for non-smokers (≈28% of their average cost vs ≈5% for obese smokers).

---

## 💡 What drives cost (final model)

| Profile change | Effect on yearly charges |
|---|---|
| Smoker, BMI < 30 | **+$13,125** |
| Smoker, BMI ≥ 30 | **≈ +$33,270** (+$13,125 smoker, +$20,145 interaction) |
| +1 year of age | ≈ +$90/yr at age 20 → ≈ +$410/yr at age 60 (accelerating) |
| Each child | ≈ +$800 |

**Example (age 45, male, 1 child, northeast):**

| Profile | Predicted charges |
|---|---:|
| Non-smoker, BMI 26 | $9,618 |
| Smoker, BMI 26 | $22,743 |
| Smoker, BMI 34 | $42,814 |

---

## ⚠️ Limitations

- **Unexplained group:** a cluster of non-smokers costs $5–25k more than predicted. No available column explains them; the cause is probably a missing variable such as pre-existing conditions. This is the main remaining source of error.
- **Small teaching dataset** (1,337 rows after de-duplication). It is not real insurance pricing data.
- **A linear model can in principle predict impossible values** (e.g. below $0) for unusual inputs.

## 🔭 Next steps

- Serve the saved pipeline as a **FastAPI** endpoint with a small Streamlit front end.
- Add **SHAP** explanations for the tree models.
- Try a quantile or Huber regression, which is less sensitive to the outlier group.

---

## 📁 Project structure

```
insurance-cost-prediction/
├── data/raw/                 # insurance.csv (not committed; download from Kaggle)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline.ipynb
│   ├── 04_feature_engineering.ipynb
│   └── 05_model_comparison.ipynb
├── src/
│   ├── data.py               # load, de-duplicate, split, preprocessor
│   ├── features.py           # engineered features
│   ├── model.py              # full pipeline builder
│   └── evaluate.py           # CV + test metrics
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   └── final_test_metrics.csv
├── models/                   # saved pipeline (not committed; regenerate via notebook 05)
└── requirements.txt
```

## ▶️ How to run

```bash
git clone https://github.com/techirum/insurance-cost-prediction.git
cd insurance-cost-prediction
python -m venv .venv
.venv\Scripts\activate        # Windows  |  source .venv/bin/activate  (Mac/Linux)
pip install -r requirements.txt
```

1. Download `insurance.csv` from Kaggle into `data/raw/`.
2. Run the notebooks in order (`01` → `05`).

## 🧰 Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · joblib · Jupyter