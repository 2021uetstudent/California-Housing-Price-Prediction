# California Housing Price Prediction: OLS vs Ridge vs Lasso

Predicting median house values for California census block groups, with feature engineering, missing-value imputation, multicollinearity analysis, and a comparison of three linear regression models: Ordinary Least Squares (OLS), Ridge (L2), and Lasso (L1).

## Problem Statement

Predict `median_house_value` using the California Housing dataset. Engineer interaction features, impute missing values, handle multicollinearity, and compare OLS, Ridge, and Lasso regression using **RMSE**, **MAE**, and **R²**.

## Dataset

- **Source:** California Housing dataset (1990 census), loaded from `housing.csv` (the Kaggle version).
- **Size:** 20,640 rows, 10 columns.
- **Target:** `median_house_value`
- **Features:** `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, and `ocean_proximity` (categorical: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`).
- **Missing values:** 207 in `total_bedrooms`.

> The notebook also loads the scikit-learn version (`fetch_california_housing`, 8 features) for comparison. The modelling uses `housing.csv` because it includes `ocean_proximity` and the raw count columns.

## Approach

1. **Load the dataset** and inspect its shape, dtypes, and statistics.
2. **Impute nulls and visualise.** A missing-value heatmap shows the gaps, and `total_bedrooms` is filled with the median (robust to outliers). A feature correlation heatmap is used to inspect multicollinearity.
3. **Engineer features:**
   - `rooms_per_household = total_rooms / households`
   - `bedrooms_per_room = total_bedrooms / total_rooms`
   - `population_per_household = population / households`
   - `income_x_rooms = median_income * rooms_per_household` (interaction term)
4. **Preprocess with a `ColumnTransformer`.** Numeric features go through `SimpleImputer(median)` and `StandardScaler`. `ocean_proximity` is one-hot encoded with `OneHotEncoder(handle_unknown="ignore")`.
5. **Model and tune.** An 80/20 train/test split (`random_state=42`) is used. OLS is the baseline. Ridge and Lasso are tuned with `GridSearchCV` (5-fold CV, `neg_root_mean_squared_error`) over `alpha` in `np.logspace(-3, 3, 13)`.
6. **Evaluate and plot.** Predicted vs actual scatter plots and residual distribution curves are drawn for each model.

## Results (test set)

| Model | Best Params | RMSE | MAE | R² |
|-------|-------------|------|-----|----|
| OLS   | `fit_intercept=True` | 72,977.49 | 51,116.28 | 0.5936 |
| Ridge | `alpha=1.0` | 72,984.40 | 51,123.55 | 0.5935 |
| Lasso | `alpha≈3.16` | 72,976.20 | 51,117.80 | 0.5936 |

## Key Takeaways

- All three models perform almost identically (R² ≈ 0.59, RMSE ≈ $73k). Lasso is marginally best, but the differences are negligible.
- Regularisation gives little benefit here. With about 12 features, a large dataset, and standardised inputs, OLS is already stable, so multicollinearity from the engineered ratio features does not noticeably hurt the fit.
- An R² of about 0.59 suggests a linear model is limiting performance. Non-linear models (Random Forest, Gradient Boosting) and geographic features (e.g. distance to coast or major cities) would likely help.
- The target is capped at $500,001, which can distort residuals at the high end.

## Tech Stack

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib

## How to Run

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

1. Download `housing.csv` (California Housing, Kaggle version) and place it in the working directory. Update the `pd.read_csv` path in the notebook if needed (it currently points to `/content/housing.csv` for Google Colab).
2. Open `RealEstateHousingPricePrediction.ipynb` in Jupyter or Colab and run all cells.

## Possible Improvements

- Fit the imputer only on the training split to avoid mild data leakage.
- Add VIF analysis or drop highly correlated features explicitly.
- Try ElasticNet, tree-based models, and spatial features.
- Handle the capped target values (e.g. remove or model them separately).
