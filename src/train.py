# -*- coding: utf-8 -*-
"""
Модуль обучения моделей классификации категории обращения и тональности.

Пайплайн:
    CSV (text, category, sentiment[, group_id])
        -> предобработка текста (src.preprocessing.clean_text)
        -> train/test split (стратификация по категории; если есть
           колонка group_id — разбиение групповое, см. _split_train_test)
        -> TF-IDF векторизация (общий векторизатор для обеих задач)
        -> LogisticRegression для категории обращения
        -> MultinomialNB (простая базовая модель) для тональности
        -> расчёт accuracy / precision / recall / F1
        -> сохранение векторизатора и моделей в models/ (joblib)
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import RUSSIAN_STOP_WORDS, clean_text

REQUIRED_COLUMNS = ["text", "category", "sentiment"]

VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
CATEGORY_MODEL_FILENAME = "category_model.joblib"
SENTIMENT_MODEL_FILENAME = "sentiment_model.joblib"


class DataValidationError(Exception):
    """Исключение при некорректном или неполном CSV-файле с данными."""


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Загружает и проверяет CSV-датасет с обращениями клиентов."""
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise DataValidationError(f"Файл с данными не найден: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"Файл с данными пуст: {csv_path}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"Не удалось прочитать файл в кодировке UTF-8: {csv_path}"
        ) from exc

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise DataValidationError(
            "В CSV-файле отсутствуют обязательные столбцы: "
            + ", ".join(missing_columns)
            + f". Обязательные столбцы: {', '.join(REQUIRED_COLUMNS)}."
        )

    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip() != ""]

    if df.empty:
        raise DataValidationError(
            "После удаления пустых строк в датасете не осталось данных для обучения."
        )

    # категории с одним-единственным примером ломают стратифицированный split
    category_counts = df["category"].value_counts()
    rare_categories = category_counts[category_counts < 2].index.tolist()
    if rare_categories:
        raise DataValidationError(
            "Следующие категории встречаются только 1 раз и не позволяют "
            "выполнить train/test split: " + ", ".join(rare_categories) +
            ". Добавьте больше примеров для этих категорий."
        )

    return df.reset_index(drop=True)


def compute_metrics(y_true, y_pred) -> dict:
    """Считает accuracy, precision, recall, F1 (weighted) и текстовый отчёт."""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_true, y_pred, zero_division=0)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
    }


def _split_train_test(df: pd.DataFrame, test_size: float, random_state: int):
    """
    Делит датасет на обучающую и тестовую выборки.

    Если в датасете есть колонка "group_id" — используется групповое
    стратифицированное разбиение (StratifiedGroupKFold): все строки с
    одинаковым group_id гарантированно попадают целиком либо в train,
    либо в test. Это важно для датасета appeals.csv, где часть строк —
    сгенерированные вариации одного и того же базового предложения
    (разные вводные фразы, синонимы, опечатки). Без учёта group_id почти
    одинаковые тексты могли бы оказаться и в train, и в test одновременно
    — модель бы не столько обобщала, сколько "узнавала" почти тот же
    текст, который уже видела, и метрики качества были бы завышены
    (это называется утечкой данных, data leakage).

    Если колонки "group_id" нет (например, датасет отредактирован
    вручную и в нём только независимые строки) — используется обычное
    стратифицированное разбиение по категории, как раньше.
    """
    if "group_id" in df.columns:
        n_splits = max(2, round(1 / test_size))
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        train_idx, test_idx = next(
            splitter.split(df, df["category"], groups=df["group_id"])
        )
        return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def train_all_models(
    csv_path: Path,
    models_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Полный цикл обучения: загрузка данных -> split -> TF-IDF ->
    обучение двух моделей -> метрики -> сохранение артефактов.

    Возвращает словарь со сводной информацией и метриками, пригодный
    для вывода в консоль (см. train_model.py).
    """
    df = load_dataset(csv_path)

    train_df, test_df = _split_train_test(df, test_size=test_size, random_state=random_state)

    X_train_text = train_df["text"].apply(clean_text)
    X_test_text = test_df["text"].apply(clean_text)
    y_cat_train, y_cat_test = train_df["category"], test_df["category"]
    y_sent_train, y_sent_test = train_df["sentiment"], test_df["sentiment"]

    # Общий TF-IDF векторизатор для обеих задач (категория и тональность).
    # ngram_range=(1, 2) специально включает биграммы: это позволяет
    # словосочетаниям вида "не работает" / "не пришел" стать отдельным
    # признаком, отличным от "работает" / "пришел" — то есть частица "не"
    # реально влияет на признаки, а не просто присутствует в тексте.
    vectorizer = TfidfVectorizer(
        stop_words=RUSSIAN_STOP_WORDS,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # --- Модель классификации категории обращения ---
    category_model = LogisticRegression(max_iter=1000)
    category_model.fit(X_train, y_cat_train)
    category_pred = category_model.predict(X_test)
    category_metrics = compute_metrics(y_cat_test, category_pred)

    # --- Простая модель классификации тональности ---
    sentiment_model = MultinomialNB()
    sentiment_model.fit(X_train, y_sent_train)
    sentiment_pred = sentiment_model.predict(X_test)
    sentiment_metrics = compute_metrics(y_sent_test, sentiment_pred)

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, models_dir / VECTORIZER_FILENAME)
    joblib.dump(category_model, models_dir / CATEGORY_MODEL_FILENAME)
    joblib.dump(sentiment_model, models_dir / SENTIMENT_MODEL_FILENAME)

    return {
        "n_rows_total": len(df),
        "n_rows_train": X_train.shape[0],
        "n_rows_test": X_test.shape[0],
        "n_features": len(vectorizer.get_feature_names_out()),
        "category_distribution": df["category"].value_counts().to_dict(),
        "sentiment_distribution": df["sentiment"].value_counts().to_dict(),
        "category_metrics": category_metrics,
        "sentiment_metrics": sentiment_metrics,
    }
