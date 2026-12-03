"""Compara clasificadores KNN con una muestra estratificada de Adult."""

import argparse
from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TARGET_COLUMN = "class"
DROP_COLUMNS = ["fnlwgt", "education", "native-country"]
K_VALUES = [3, 5, 7, 11, 15, 21, 31]
WEIGHT_VALUES = ["uniform", "distance"]
METRIC_VALUES = ["euclidean", "manhattan"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara clasificadores KNN con el dataset Adult de OpenML."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10_000,
        help="Maximo de registros a usar (por defecto: 10000).",
    )
    args = parser.parse_args(argv)
    if args.samples < 10:
        parser.error("--samples debe ser al menos 10.")
    return args


def load_data(sample_limit: int) -> tuple[pd.DataFrame, pd.Series]:
    dataset = fetch_openml("adult", version=2, as_frame=True)
    frame = dataset.frame.dropna().copy()

    required_columns = {TARGET_COLUMN, *DROP_COLUMNS}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "El dataset Adult no contiene las columnas esperadas: "
            + ", ".join(sorted(missing_columns))
        )

    if len(frame) > sample_limit:
        frame, _ = train_test_split(
            frame,
            train_size=sample_limit,
            random_state=RANDOM_STATE,
            stratify=frame[TARGET_COLUMN],
        )

    target_labels = (
        frame[TARGET_COLUMN]
        .astype("string")
        .str.strip()
        .str.rstrip(".")
    )
    target = target_labels.map({"<=50K": 0, ">50K": 1})
    if target.isna().any():
        unexpected = sorted(target_labels[target.isna()].dropna().unique().tolist())
        raise ValueError(f"El dataset contiene clases inesperadas: {unexpected}")

    features = frame.drop(columns=[TARGET_COLUMN, *DROP_COLUMNS])
    return features, target.astype("int8")


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    if not numeric_columns and not categorical_columns:
        raise ValueError("No se encontraron columnas para entrenar el clasificador.")

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", StandardScaler(), numeric_columns))
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    features, target = load_data(args.samples)
    print(f"Registros utilizados: {len(features)}")
    print(features.head(), "\n")

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_validation,
    )

    preprocessor = make_preprocessor(features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_validation_processed = preprocessor.transform(X_validation)
    print(
        f"Train: {len(X_train)} | Validacion: {len(X_validation)} | "
        f"Test: {len(X_test)} | Caracteristicas: {X_train_processed.shape[1]}\n"
    )

    baseline = y_test.value_counts(normalize=True).max()
    print(f"Baseline en test (clase mayoritaria): {baseline:.4f}\n")

    k_values = [k for k in K_VALUES if k <= len(y_train)]
    results = []
    for k in k_values:
        for weights in WEIGHT_VALUES:
            for metric in METRIC_VALUES:
                model = KNeighborsClassifier(
                    n_neighbors=k,
                    weights=weights,
                    metric=metric,
                    n_jobs=-1,
                )
                model.fit(X_train_processed, y_train)
                predictions = model.predict(X_validation_processed)
                results.append(
                    {
                        "k": k,
                        "weights": weights,
                        "metric": metric,
                        "accuracy": accuracy_score(y_validation, predictions),
                    }
                )

    results_frame = pd.DataFrame(results).sort_values(
        "accuracy", ascending=False, kind="stable"
    )
    k5_result = results_frame[
        (results_frame["k"] == 5)
        & (results_frame["weights"] == "uniform")
        & (results_frame["metric"] == "euclidean")
    ]
    if not k5_result.empty:
        print(f"Accuracy de validacion con k=5: {k5_result.iloc[0]['accuracy']:.4f}")

    print("\nComparacion de parametros (validacion):")
    print(results_frame.head(10).to_string(index=False))

    best = results_frame.iloc[0]
    best_k = int(best["k"])
    best_weights = str(best["weights"])
    best_metric = str(best["metric"])

    preprocessor.fit(X_train_validation)
    X_train_final = preprocessor.transform(X_train_validation)
    X_test_processed = preprocessor.transform(X_test)
    best_model = KNeighborsClassifier(
        n_neighbors=best_k,
        weights=best_weights,
        metric=best_metric,
        n_jobs=-1,
    )
    best_model.fit(X_train_final, y_train_validation)
    test_predictions = best_model.predict(X_test_processed)

    print(
        f"\nMejor combinacion: k={best_k}, weights={best_weights}, "
        f"metric={best_metric}"
    )
    print(f"Accuracy final en test: {accuracy_score(y_test, test_predictions):.4f}")
    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["<=50K", ">50K"],
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
