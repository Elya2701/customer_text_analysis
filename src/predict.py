# -*- coding: utf-8 -*-
"""
Модуль загрузки обученных моделей и получения предсказаний для новых
текстовых обращений. Используется приложением app.py (Streamlit).
"""
from pathlib import Path

import joblib
import pandas as pd

from src.keywords import extract_keywords
from src.preprocessing import clean_text
from src.sentiment_lexicon import lexicon_sentiment_hint
from src.train import (
    CATEGORY_MODEL_FILENAME,
    SENTIMENT_MODEL_FILENAME,
    VECTORIZER_FILENAME,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

VECTORIZER_PATH = MODELS_DIR / VECTORIZER_FILENAME
CATEGORY_MODEL_PATH = MODELS_DIR / CATEGORY_MODEL_FILENAME
SENTIMENT_MODEL_PATH = MODELS_DIR / SENTIMENT_MODEL_FILENAME

# Если TF-IDF нашёл в тексте не больше этого числа знакомых слов —
# считаем, что модели физически не на чем строить уверенное
# предсказание тональности, и подключаем словарную подсказку
# (см. src/sentiment_lexicon.py).
SPARSE_VECTOR_THRESHOLD = 2


class ModelsNotTrainedError(Exception):
    """Модели ещё не обучены (нет файлов в models/)."""


class EmptyTextError(Exception):
    """Текст обращения пуст (в том числе после очистки)."""


def models_exist() -> bool:
    """Проверяет, что все три артефакта (векторизатор + 2 модели) на месте."""
    return (
        VECTORIZER_PATH.exists()
        and CATEGORY_MODEL_PATH.exists()
        and SENTIMENT_MODEL_PATH.exists()
    )


def load_artifacts():
    """
    Загружает векторизатор и обе модели из models/.

    Вызывает ModelsNotTrainedError, если модели ещё не обучены —
    пользователю нужно сначала запустить python train_model.py.
    """
    if not models_exist():
        raise ModelsNotTrainedError(
            "Модели не найдены. Сначала запустите: python train_model.py"
        )

    vectorizer = joblib.load(VECTORIZER_PATH)
    category_model = joblib.load(CATEGORY_MODEL_PATH)
    sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)

    return vectorizer, category_model, sentiment_model


def predict_single(
    text: str,
    vectorizer,
    category_model,
    sentiment_model,
    top_n_keywords: int = 5,
) -> dict:
    """
    Возвращает предсказанную категорию, тональность и ключевые слова
    для одного текста обращения.
    """
    if text is None or not str(text).strip():
        raise EmptyTextError("Введите текст обращения перед анализом.")

    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyTextError(
            "После очистки текст обращения оказался пустым "
            "(проверьте, что сообщение содержит слова, а не только символы)."
        )

    vector = vectorizer.transform([cleaned])
    category = category_model.predict(vector)[0]
    sentiment = sentiment_model.predict(vector)[0]

    # Словарный fallback для тональности: если TF-IDF нашёл в тексте
    # очень мало знакомых слов, у обученной модели попросту нет
    # достаточных оснований для уверенного предсказания — в этом
    # случае дополнительно проверяем явную оценочную лексику
    # (см. src/sentiment_lexicon.py). Если TF-IDF нашёл достаточно
    # признаков — решение модели не переопределяется.
    if vector.nnz <= SPARSE_VECTOR_THRESHOLD:
        hint = lexicon_sentiment_hint(cleaned)
        if hint is not None:
            sentiment = hint

    keywords = extract_keywords(text, vectorizer, top_n=top_n_keywords)

    return {
        "category": category,
        "sentiment": sentiment,
        "keywords": keywords,
    }


def predict_dataframe(
    df: pd.DataFrame,
    vectorizer,
    category_model,
    sentiment_model,
    top_n_keywords: int = 5,
) -> pd.DataFrame:
    """
    Прогоняет через модели все строки df (должен содержать столбец "text")
    и возвращает новый DataFrame с результатами анализа по каждой строке.
    Пустые/некорректные обращения не приводят к падению — для них
    выводится пометка "нет данных".
    """
    records = []
    for _, row in df.iterrows():
        raw_text = row.get("text", "")
        try:
            result = predict_single(
                raw_text, vectorizer, category_model, sentiment_model, top_n_keywords
            )
            records.append(
                {
                    "text": raw_text,
                    "категория": result["category"],
                    "тональность": result["sentiment"],
                    "ключевые_слова": ", ".join(result["keywords"]),
                }
            )
        except EmptyTextError:
            records.append(
                {
                    "text": raw_text,
                    "категория": "нет данных (пустой текст)",
                    "тональность": "нет данных (пустой текст)",
                    "ключевые_слова": "",
                }
            )

    return pd.DataFrame(
        records, columns=["text", "категория", "тональность", "ключевые_слова"]
    )
