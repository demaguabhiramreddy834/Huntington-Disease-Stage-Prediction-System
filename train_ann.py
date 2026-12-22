"""Train and evaluate a feed-forward ANN for Huntington disease stage classification."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "Huntington_Disease_Dataset.csv"
MODELS_DIR = PROJECT_DIR / "models"
PLOTS_DIR = PROJECT_DIR / "plots"
TARGET = "Disease_Stage"
DROP_COLUMNS = ["Patient_ID", "Random_Protein_Sequence", "Random_Gene_Sequence"]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Place Huntington_Disease_Dataset.csv in the data folder."
        )

    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Dataset must contain a {TARGET!r} column.")
    data = data.dropna(subset=[TARGET]).drop(
        columns=[column for column in DROP_COLUMNS if column in data.columns]
    )

    features = data.drop(columns=[TARGET])
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    if not numeric_columns and not categorical_columns:
        raise ValueError("The dataset has no usable feature columns.")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        data[TARGET].astype(str),
        test_size=0.2,
        random_state=SEED,
        stratify=data[TARGET].astype(str),
    )

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        random_state=SEED,
        verbose=True,
    )
    model.fit(X_train_ready, y_train_encoded)

    predictions = model.predict(X_test_ready)
    accuracy = accuracy_score(y_test_encoded, predictions)
    print(f"\nDataset shape: {data.shape}")
    print(f"Training rows: {len(X_train):,}; test rows: {len(X_test):,}")
    print(f"ANN iterations: {model.n_iter_}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(
        classification_report(
            y_test_encoded,
            predictions,
            labels=range(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "ann_model.joblib")
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.joblib")

    metadata = {
        "feature_columns": features.columns.tolist(),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "classes": label_encoder.classes_.tolist(),
        "test_accuracy": float(accuracy),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "ann_iterations": int(model.n_iter_),
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    display = ConfusionMatrixDisplay.from_predictions(
        y_test_encoded,
        predictions,
        labels=range(len(label_encoder.classes_)),
        display_labels=label_encoder.classes_,
        xticks_rotation=45,
        cmap="Blues",
    )
    display.figure_.tight_layout()
    display.figure_.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(display.figure_)
    print(f"Saved trained ANN and preprocessing artifacts to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
