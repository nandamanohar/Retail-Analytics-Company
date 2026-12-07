from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "G1.csv"
MODEL_PATH = BASE_DIR / "retail_svm_model.joblib"
TARGET_COLUMN = "Best_Shopping_Mode"
EXCLUDED_COLUMNS = {TARGET_COLUMN, "Response_ID", "Timestamp"}


def build_model(features: pd.DataFrame) -> Pipeline:
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_columns),
            ("categorical", categorical_transformer, categorical_columns),
        ]
    )
    classifier = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def load_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in {data_path}")

    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    if "Age" in data.columns:
        data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
    features = data.drop(columns=EXCLUDED_COLUMNS, errors="ignore")
    target = data[TARGET_COLUMN]
    return features, target


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    features, target = load_data(data_path)
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = build_model(features)
    model.fit(train_features, train_target)

    predictions = model.predict(test_features)
    metrics = {
        "accuracy": float(accuracy_score(test_target, predictions)),
        "classification_report": classification_report(
            test_target,
            predictions,
            zero_division=0,
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return metrics


def predict_shopping_mode(
    customer: dict[str, Any],
    model_path: Path = MODEL_PATH,
) -> tuple[str, dict[str, float]]:
    model = joblib.load(model_path)
    features, _ = load_data()
    defaults: dict[str, Any] = {}
    for column in features.columns:
        if pd.api.types.is_numeric_dtype(features[column]):
            defaults[column] = float(features[column].median())
        else:
            modes = features[column].mode(dropna=True)
            defaults[column] = modes.iloc[0] if not modes.empty else ""

    defaults.update(customer)
    input_data = pd.DataFrame([{column: defaults[column] for column in features.columns}])
    prediction = str(model.predict(input_data)[0])

    probabilities: dict[str, float] = {}
    if hasattr(model.named_steps["classifier"], "predict_proba"):
        for label, probability in zip(
            model.classes_,
            model.predict_proba(input_data)[0],
        ):
            probabilities[str(label)] = float(probability)
    return prediction, probabilities


if __name__ == "__main__":
    results = train_and_save()
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(results["classification_report"])