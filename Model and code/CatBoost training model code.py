"""
Machine Learning Framework for CO2 Adsorption Performance Prediction

Algorithm:
    CatBoost Regressor + GridSearchCV

Outputs:
    - Best trained model
    - Data scaler
    - SHAP feature importance
    - Prediction results

Author: Open-source version
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor

import shap


# Prevent thread conflicts on some Windows systems
os.environ["OMP_NUM_THREADS"] = "1"


# ============================
# Data Quality Inspection
# ============================
def analyze_data_quality(features: pd.DataFrame):
    """
    Perform basic data quality checks:
        1. Detect constant columns
        2. Detect highly correlated features
    """

    print("\n========= Data Quality Check =========")

    # Detect constant features
    variances = features.var()
    constant_cols = variances[variances == 0].index.tolist()

    if constant_cols:
        print("Warning: Constant features detected:")
        print(constant_cols)
    else:
        print("No constant features detected.")

    # Detect highly correlated features
    corr_matrix = features.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    high_corr = [col for col in upper.columns if any(upper[col] > 0.95)]

    if high_corr:
        print("\nHighly correlated features detected (>0.95):")
        for col in high_corr:
            correlated_with = upper.index[upper[col] > 0.95].tolist()
            print(f"{col} correlated with {correlated_with}")
    else:
        print("No severe multicollinearity detected.")

    print("======================================\n")


# ============================
# Main workflow
# ============================
def main():

    # ----------------------------
    # Paths (relative for GitHub)
    # ----------------------------
    data_path = os.path.join("data", "dataset.xlsx")
    output_dir = "results"
    model_dir = "models"

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # ----------------------------
    # Load dataset
    # ----------------------------
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Place dataset inside the 'data/' directory."
        )

    data = pd.read_excel(data_path)

    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    analyze_data_quality(X)

    # ----------------------------
    # Feature standardization
    # ----------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    # ----------------------------
    # Train-test split
    # ----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.3,
        random_state=42
    )

    # ----------------------------
    # Hyperparameter search space
    # ----------------------------
    param_grid = {

        "n_estimators": [300, 500, 800],

        "depth": [4, 6, 8],

        "learning_rate": [0.01, 0.05, 0.1],

        # Random Subspace Method
        "rsm": [0.5, 0.6, 0.7],

        # Regularization
        "l2_leaf_reg": [1, 3, 5],

        # Sample ratio
        "subsample": [0.7, 0.8],

        "bootstrap_type": ["Bernoulli"]
    }

    # ----------------------------
    # Model initialization
    # ----------------------------
    model = CatBoostRegressor(
        loss_function="RMSE",
        random_state=42,
        verbose=0,
        thread_count=1
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=5,
        n_jobs=4,
        verbose=1
    )

    print("Training CatBoost model with GridSearchCV...")

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("Best parameters:")
    print(grid_search.best_params_)

    # ----------------------------
    # Model evaluation
    # ----------------------------
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print(f"Train R²: {train_r2:.4f}")
    print(f"Test  R²: {test_r2:.4f}")

    # ----------------------------
    # Save model
    # ----------------------------
    joblib.dump(best_model, os.path.join(model_dir, "catboost_model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))

    # ----------------------------
    # SHAP analysis
    # ----------------------------
    print("Running SHAP analysis...")

    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_train)

    shap_importance = np.abs(shap_values).mean(axis=0)

    shap_importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": shap_importance
    }).sort_values(by="Importance", ascending=False)

    print("\nFeature importance:")
    print(shap_importance_df)

    # ----------------------------
    # Save results
    # ----------------------------
    result_file = os.path.join(output_dir, "model_results.xlsx")

    with pd.ExcelWriter(result_file) as writer:

        pd.DataFrame({
            "Metric": ["Train R2", "Test R2"],
            "Value": [train_r2, test_r2]
        }).to_excel(writer, sheet_name="Performance", index=False)

        shap_importance_df.to_excel(
            writer,
            sheet_name="SHAP_importance",
            index=False
        )

        pd.DataFrame({
            "True": y_test,
            "Predicted": y_test_pred
        }).to_excel(
            writer,
            sheet_name="Test_predictions",
            index=False
        )

    print(f"\nResults saved to: {result_file}")


# ============================
# Entry
# ============================
if __name__ == "__main__":
    main()