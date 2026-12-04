from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "beer_profile_and_ratings.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "beer_overall_model.joblib"

TASTE_FEATURES = [
    "Astringency",
    "Body",
    "Alcohol",
    "Bitter",
    "Sweet",
    "Sour",
    "Salty",
    "Fruits",
    "Hoppy",
    "Spices",
    "Malty",
]
DETAIL_RATING_FEATURES = [
    "review_aroma",
    "review_appearance",
    "review_palate",
    "review_taste",
]
FEATURES = ["Style", "ABV"] + TASTE_FEATURES + DETAIL_RATING_FEATURES
TASTE_ONLY_FEATURES = ["Style", "ABV"] + TASTE_FEATURES
DEFAULT_FEATURES = TASTE_FEATURES + DETAIL_RATING_FEATURES
TARGET = "review_overall"
RANDOM_STATE = 42


def build_pipeline(regressor, features):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "style",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["Style"],
            ),
            ("numeric", SimpleImputer(strategy="median"), features[1:]),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            ("regressor", regressor),
        ]
    )


def model_candidates():
    return [
        (
            "Random Forest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "regressor__n_estimators": [150, 300],
                "regressor__min_samples_leaf": [1, 2],
            },
        ),
        (
            "Extra Trees",
            ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "regressor__n_estimators": [150, 300],
                "regressor__min_samples_leaf": [1, 2],
            },
        ),
        (
            "Gradient Boosting",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__max_iter": [150, 250],
                "regressor__learning_rate": [0.05, 0.1],
            },
        ),
    ]


def evaluate_models(X_train, X_test, y_train, y_test, features, cv):
    results = []
    for name, regressor, parameter_grid in model_candidates():
        search = GridSearchCV(
            build_pipeline(regressor, features),
            parameter_grid,
            scoring="r2",
            cv=cv,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        predictions = search.best_estimator_.predict(X_test)
        results.append(
            {
                "name": name,
                "search": search,
                "r2": float(search.best_estimator_.score(X_test, y_test)),
                "mae": float(np.mean(np.abs(y_test.to_numpy() - predictions))),
                "rmse": float(np.sqrt(np.mean((y_test.to_numpy() - predictions) ** 2))),
            }
        )
    return results


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"CSV에서 필요한 열을 찾을 수 없습니다: {', '.join(missing_columns)}")

    data = data[required_columns].dropna(subset=[TARGET])
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    detailed_results = evaluate_models(
        X_train, X_test, y_train, y_test, FEATURES, cv
    )
    print("세부 평점까지 사용한 모델 성능 (테스트 데이터)")
    for result in detailed_results:
        print(
            f"{result['name']}: R² {result['r2']:.3f}, "
            f"MAE {result['mae']:.3f}, RMSE {result['rmse']:.3f}, "
            f"교차검증 R² {result['search'].best_score_:.3f}"
        )
        print(f"  최적 설정: {result['search'].best_params_}")

    taste_results = evaluate_models(
        X_train[TASTE_ONLY_FEATURES],
        X_test[TASTE_ONLY_FEATURES],
        y_train,
        y_test,
        TASTE_ONLY_FEATURES,
        cv,
    )
    best_taste = max(taste_results, key=lambda result: result["search"].best_score_)
    best_detailed = max(
        detailed_results, key=lambda result: result["search"].best_score_
    )
    print("\n입력 변수별 최적 모델 R² 비교 (테스트 데이터)")
    print(
        f"맛 수치만 사용 ({best_taste['name']}): "
        f"R² {best_taste['r2']:.3f}"
    )
    print(
        f"세부 평점까지 사용 ({best_detailed['name']}): "
        f"R² {best_detailed['r2']:.3f}"
    )

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": best_detailed["search"].best_estimator_,
            "features": FEATURES,
            "styles": sorted(data["Style"].dropna().unique().tolist()),
            "style_review_means": (
                data.groupby("Style")[DETAIL_RATING_FEATURES].mean().to_dict(orient="index")
            ),
            "target": TARGET,
            "input_defaults": data[DEFAULT_FEATURES].mean().to_dict(),
            "input_ranges": {
                column: (float(data[column].min()), float(data[column].max()))
                for column in DEFAULT_FEATURES
            },
            "abv_range": (float(data["ABV"].min()), float(data["ABV"].max())),
        },
        MODEL_PATH,
    )

    print(f"\n선택된 모델: {best_detailed['name']}")
    print(f"모델 저장 위치: {MODEL_PATH}")


if __name__ == "__main__":
    main()
