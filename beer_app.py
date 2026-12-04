from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "beer_overall_model.joblib"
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
INPUT_FEATURES = TASTE_FEATURES + DETAIL_RATING_FEATURES
FEATURE_LABELS = {
    "Astringency": "떫은맛",
    "Body": "바디감",
    "Alcohol": "알코올감",
    "Bitter": "쓴맛",
    "Sweet": "단맛",
    "Sour": "신맛",
    "Salty": "짠맛",
    "Fruits": "과일향",
    "Hoppy": "홉 향",
    "Spices": "향신료 향",
    "Malty": "맥아 향",
    "review_aroma": "향 평점",
    "review_appearance": "외관 평점",
    "review_palate": "입안 느낌 평점",
    "review_taste": "맛 평점",
}


def read_number(prompt, minimum, maximum, default=None):
    while True:
        if default is None:
            raw_value = input(prompt).strip()
        else:
            raw_value = input(f"{prompt} [{default:.2f}]: ").strip()
            if not raw_value:
                return default
        try:
            value = float(raw_value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if minimum <= value <= maximum:
            return value
        print(f"{minimum:.2f}부터 {maximum:.2f} 사이의 값을 입력해 주세요.")


def print_styles(styles):
    print("\n맥주 스타일 목록 (번호를 입력하거나, 일부 글자로 검색하세요):")
    for index, style in enumerate(styles, start=1):
        print(f"{index:3}. {style}")


def read_style(styles):
    while True:
        value = input("스타일 번호 또는 검색어: ").strip()
        if value.isdigit():
            index = int(value)
            if 1 <= index <= len(styles):
                return styles[index - 1]
            print(f"1부터 {len(styles)} 사이의 번호를 입력해 주세요.")
            continue

        matches = [
            (index, style)
            for index, style in enumerate(styles, start=1)
            if value.casefold() in style.casefold()
        ]
        if len(matches) == 1:
            return matches[0][1]
        if matches:
            print("검색 결과:")
            for index, style in matches:
                print(f"{index:3}. {style}")
            print("표시된 번호를 입력하거나 검색어를 더 구체적으로 입력해 주세요.")
        else:
            print("일치하는 스타일이 없습니다. 번호나 다른 검색어를 입력해 주세요.")


def read_profile(bundle):
    styles = bundle["styles"]
    defaults = bundle["input_defaults"]
    input_ranges = bundle["input_ranges"]
    abv_min, abv_max = bundle["abv_range"]
    profile = {
        "Style": read_style(styles),
        "ABV": read_number("도수 ABV", abv_min, abv_max),
    }

    for feature in INPUT_FEATURES:
        minimum, maximum = input_ranges[feature]
        label = FEATURE_LABELS[feature]
        profile[feature] = read_number(
            f"{label} ({feature})",
            minimum,
            maximum,
            default=defaults[feature],
        )
    return profile


def read_recommendation_profile(bundle):
    defaults = bundle["input_defaults"]
    input_ranges = bundle["input_ranges"]
    abv_min, abv_max = bundle["abv_range"]
    profile = {
        "ABV": read_number("도수 ABV", abv_min, abv_max),
    }

    for feature in TASTE_FEATURES:
        minimum, maximum = input_ranges[feature]
        label = FEATURE_LABELS[feature]
        profile[feature] = read_number(
            f"{label} ({feature})",
            minimum,
            maximum,
            default=defaults[feature],
        )
    return profile


def predict_score(model, profile, features):
    input_data = pd.DataFrame([profile], columns=features)
    return float(model.predict(input_data)[0])


def print_score(label, score):
    print(f"{label}: {score:.2f} / 5")


def predict_one(bundle):
    profile = read_profile(bundle)
    score = predict_score(bundle["model"], profile, bundle["features"])
    print_score("예상 종합 평점", score)


def compare_beers(bundle):
    print("\n첫 번째 맥주 정보를 입력하세요.")
    first_profile = read_profile(bundle)
    print("\n두 번째 맥주 정보를 입력하세요.")
    second_profile = read_profile(bundle)

    first_score = predict_score(bundle["model"], first_profile, bundle["features"])
    second_score = predict_score(bundle["model"], second_profile, bundle["features"])
    print_score("첫 번째 맥주 예상 종합 평점", first_score)
    print_score("두 번째 맥주 예상 종합 평점", second_score)
    if first_score > second_score:
        print(f"첫 번째 맥주의 평점이 {first_score - second_score:.2f}점 높습니다.")
    elif second_score > first_score:
        print(f"두 번째 맥주의 평점이 {second_score - first_score:.2f}점 높습니다.")
    else:
        print("두 맥주의 예상 종합 평점이 같습니다.")


def recommend_styles(bundle):
    print("추천 조건을 입력하세요. 스타일별 세부 평점은 데이터의 스타일 평균값을 사용합니다.")
    profile = read_recommendation_profile(bundle)
    candidates = pd.DataFrame(
        [
            {
                **profile,
                "Style": style,
                **bundle["style_review_means"][style],
            }
            for style in bundle["styles"]
        ],
        columns=bundle["features"],
    )
    candidates["예상 종합 평점"] = bundle["model"].predict(candidates)
    top_styles = candidates.nlargest(5, "예상 종합 평점")

    print("\n입력 조건에서 예상 종합 평점이 높은 스타일:")
    for _, row in top_styles.iterrows():
        print(f"- {row['Style']}: {row['예상 종합 평점']:.2f} / 5")


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"학습된 종합 평점 모델이 없습니다: {MODEL_PATH}\n"
            "먼저 train_model.py를 실행해 모델을 만들어 주세요."
        )

    bundle = joblib.load(MODEL_PATH)
    print_styles(bundle["styles"])

    actions = {
        "1": lambda: predict_one(bundle),
        "2": lambda: compare_beers(bundle),
        "3": lambda: recommend_styles(bundle),
    }

    while True:
        print("\n=== 맥주 종합 평점 예측 프로그램 ===")
        print("1. 맥주 종합 평점 예측")
        print("2. 두 맥주 예상 평점 비교")
        print("3. 조건에 맞는 맥주 스타일 추천")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()

        if choice == "0":
            print("프로그램을 종료합니다.")
            break
        action = actions.get(choice)
        if action is None:
            print("0~3 중에서 선택해 주세요.")
            continue
        action()


if __name__ == "__main__":
    main()
