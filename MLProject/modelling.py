import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import os
import sys
import warnings

if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    file_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "telco_churn_preprocessing_train.csv"
    )

    data = pd.read_csv(file_path)
    X = data.drop(columns=["Churn"])
    y = data["Churn"]

    input_example = X[0:5]

    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X, y)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        accuracy = model.score(X, y)
        mlflow.log_metric("accuracy", accuracy)