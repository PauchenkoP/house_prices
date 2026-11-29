import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import cross_val_score

train = pd.read_csv("../train.csv")
test = pd.read_csv("../test.csv")

test_ids = test["Id"]
X = train.drop(columns=["Id", "SalePrice"])
X_test = test.drop(columns=["Id"])
y = np.log1p(train["SalePrice"])

cat_cols = X.select_dtypes(exclude="number").columns.tolist()
all_X = pd.concat([X, X_test], axis=0, ignore_index=True)
all_X[cat_cols] = all_X[cat_cols].fillna("None").astype("category")

X = all_X.iloc[:len(X)]
X_test = all_X.iloc[len(X):]

model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    random_state=66,
    verbose=-1,
)

neg_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring='neg_root_mean_squared_error',
)

scores = -neg_scores

print("RMSE by folds:", np.round(scores, 5).tolist())
print("Mean RMSE:", np.round(scores.mean(), 5))

model.fit(X, y)

preds_dollars = np.expm1(model.predict(X_test))

submission = pd.DataFrame({
    "Id": test_ids,
    "SalePrice": preds_dollars,
})

submission.to_csv("submission.csv", index=False)