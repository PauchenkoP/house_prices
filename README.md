# House Prices – Advanced Regression Techniques

End-to-end machine learning solution for the [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) competition. The task is to predict residential home prices in Ames, Iowa based on 79 explanatory variables.

## Approach

**Target transformation:** `log1p` on `SalePrice` to reduce right skew; predictions are converted back to dollar space with `expm1`.

**Categorical features:** label-encoded via pandas `category` dtype; missing values are filled with `"None"`. To keep the encoding consistent between train and test, categories are fitted on the concatenated train+test set.

**Model:** LightGBM Regressor (gradient boosting on decision trees) with `n_estimators=1000`, `learning_rate=0.01`, `random_state=66`.

**Validation:** 5-fold cross-validation, RMSE on the log-transformed target.

## Results

| Metric | Value |
|---|---|
| CV RMSE per fold | `[0.1207, 0.13984, 0.13067, 0.11635, 0.13108]` |
| CV RMSE (mean) | `0.12773` |
| Kaggle Public LB | `0.12894` |

## Project structure

```text
house_prices/
├── src
│  └── house_lgbm.py    Main training + submission script
├── .gitignore          Ignored files
├── README.md           Project description
└── requirements.txt    Project dependencies
```

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/PauchenkoP/house_prices.git
   cd house_prices
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) and place them in the project root.
4. Run training:
   ```bash
   python house_lgbm.py
   ```
5. A `submission.csv` will be generated in the project root – ready to upload to Kaggle.

## Tech stack

- Python 3.15
- pandas, numpy
- scikit-learn
- LightGBM