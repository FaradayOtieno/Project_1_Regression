
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate,
    GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from mlflow.models import infer_signature


# ==========================================================
# 1. LOAD DATASET
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR
    / "data"
    / "ecommerce_sales_analytics_5000.csv"
)

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================================
# 2. PREPARE MODELLING DATA
# ==========================================================

model_df = df.drop(
    columns=["order_id", "customer_id", "order_date"]
).copy()

X = model_df.drop(columns=["revenue"])
y = model_df["revenue"]


# ==========================================================
# 3. TRAIN-TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================================
# 4. PREPROCESSING
# ==========================================================

categorical_features = X_train.select_dtypes(
    include="object"
).columns

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ==========================================================
# 5. DEFINE MODELS
# ==========================================================

tree_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("regressor", DecisionTreeRegressor(random_state=42))
    ]
)

rf_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ]
)


# ==========================================================
# 6. CONFIGURE MLFLOW
# ==========================================================

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("Ecommerce Revenue Prediction")


# ==========================================================
# 7. COMMON MODEL EVALUATION AND LOGGING FUNCTION
# ==========================================================

def log_model_results(
    model,
    model_name,
    artifact_name,
    model_params,
    additional_metrics=None
):

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    metrics = {
        "Train_MAE": mean_absolute_error(y_train, train_pred),
        "Train_RMSE": np.sqrt(mean_squared_error(y_train, train_pred)),
        "Train_R2": r2_score(y_train, train_pred),

        "Test_MAE": mean_absolute_error(y_test, test_pred),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, test_pred)),
        "Test_R2": r2_score(y_test, test_pred)
    }

    metrics["R2_Gap"] = metrics["Train_R2"] - metrics["Test_R2"]

    if additional_metrics:
        metrics.update(additional_metrics)

    params = {
        "model_type": model_name,
        "test_size": 0.20,
        "random_state": 42,
        "encoding": "OneHotEncoder",
        "drop_first": True,
        "handle_unknown": "ignore"
    }

    params.update(model_params)

    mlflow.log_params({
        key: str(value) for key, value in params.items()
    })

    mlflow.log_metrics(metrics)

    signature = infer_signature(X_train, train_pred)

    mlflow.sklearn.log_model(
        sk_model=model,
        name=artifact_name,
        signature=signature,
        input_example=X_train.head(5),
        serialization_format="cloudpickle"
    )

    print(f"\n{model_name} RESULTS")
    print("-----------------------------------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("Run ID:", mlflow.active_run().info.run_id)


# ==========================================================
# 8. DECISION TREE
# ==========================================================

with mlflow.start_run(run_name="Decision Tree - Baseline"):

    tree_model.fit(X_train, y_train)

    log_model_results(
        model=tree_model,
        model_name="Decision Tree",
        artifact_name="decision_tree",
        model_params={
            "max_depth": "None",
            "random_state": 42
        }
    )


# ==========================================================
# 9. RANDOM FOREST WITH CROSS-VALIDATION
# ==========================================================

cv = KFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

with mlflow.start_run(run_name="Random Forest - Baseline"):

    cv_results = cross_validate(
        clone(rf_model),
        X_train,
        y_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        return_train_score=True,
        n_jobs=1
    )

    cv_summary = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "R2"],
        "Mean": [
            -cv_results["test_MAE"].mean(),
            -cv_results["test_RMSE"].mean(),
            cv_results["test_R2"].mean()
        ],
        "Std": [
            cv_results["test_MAE"].std(),
            cv_results["test_RMSE"].std(),
            cv_results["test_R2"].std()
        ]
    })

    mlflow.log_text(
        cv_summary.to_csv(index=False),
        "cross_validation_results.csv"
    )

    cv_metrics = {
        "CV_MAE_mean": cv_summary.loc[0, "Mean"],
        "CV_MAE_std": cv_summary.loc[0, "Std"],
        "CV_RMSE_mean": cv_summary.loc[1, "Mean"],
        "CV_RMSE_std": cv_summary.loc[1, "Std"],
        "CV_R2_mean": cv_summary.loc[2, "Mean"],
        "CV_R2_std": cv_summary.loc[2, "Std"]
    }

    rf_model.fit(X_train, y_train)

    log_model_results(
        model=rf_model,
        model_name="Random Forest",
        artifact_name="random_forest",
        model_params={
            "n_estimators": 100,
            "random_state": 42,
            "n_jobs": -1,
            "cv_folds": 10
        },
        additional_metrics=cv_metrics
    )


# ==========================================================
# 10. RANDOM FOREST HYPERPARAMETER TUNING
# ==========================================================

param_grid = {
    "regressor__max_features": [0.5, 1.0],
    "regressor__min_samples_leaf": [1, 2],
    "regressor__max_depth": [None, 20]
}

rf_grid_search = GridSearchCV(
    estimator=clone(rf_model),
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    refit=True,
    return_train_score=True,
    n_jobs=1,
    verbose=1
)


with mlflow.start_run(run_name="Random Forest - Tuned"):

    rf_grid_search.fit(X_train, y_train)

    best_model = rf_grid_search.best_estimator_

    # Prepare hyperparameter search results
    tuning_results = pd.DataFrame(
        rf_grid_search.cv_results_
    )

    tuning_results["mean_test_RMSE"] = (
        -tuning_results["mean_test_score"]
    )

    tuning_results["mean_train_RMSE"] = (
        -tuning_results["mean_train_score"]
    )

    tuning_results = tuning_results[
        [
            "params",
            "mean_test_RMSE",
            "std_test_score",
            "mean_train_RMSE",
            "rank_test_score"
        ]
    ]

    # Save tuning results as an MLflow artifact
    mlflow.log_text(
        tuning_results.to_csv(index=False),
        "hyperparameter_tuning_results.csv"
    )

    print("\nBEST RANDOM FOREST PARAMETERS")
    print(rf_grid_search.best_params_)

    print(
        "Best CV RMSE:",
        -rf_grid_search.best_score_
    )

    log_model_results(
        model=best_model,
        model_name="Tuned Random Forest",
        artifact_name="tuned_random_forest",
        model_params={
            **rf_grid_search.best_params_,
            "cv_folds": 10
        },
        additional_metrics={
            "Best_CV_RMSE": -rf_grid_search.best_score_
        }
    )


print("\nALL MODEL EXPERIMENTS COMPLETED SUCCESSFULLY!")