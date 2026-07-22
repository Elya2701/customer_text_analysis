# -*- coding: utf-8 -*-
"""
Модуль выделения ключевых слов обращения.

Ключевые слова выделяются на основе TF-IDF: для текста строится вектор
с использованием уже обученного векторизатора (см. src/train.py), после
чего отбираются слова (признаки) с наибольшим весом. Поскольку словарь
векторизатора построен на русскоязычном датасете, ключевые слова
получаются на русском языке.
"""
from src.preprocessing import clean_text


def extract_keywords(text: str, vectorizer, top_n: int = 5) -> list:
    """
    Возвращает список из top_n ключевых слов текста на основе TF-IDF.

    Параметры
    ----------
    text : str
        Исходный (ещё не очищенный) текст обращения.
    vectorizer : sklearn.feature_extraction.text.TfidfVectorizer
        Уже обученный (fit) векторизатор из models/tfidf_vectorizer.joblib.
    top_n : int
        Максимальное количество ключевых слов.

    Возвращает
    ----------
    list[str]
        Ключевые слова, отсортированные по убыванию значимости.
        Пустой список, если текст пустой или не содержит слов из словаря.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    vector = vectorizer.transform([cleaned])
    if vector.nnz == 0:
        # ни одно слово текста не встретилось в обучающем словаре
        return []

    feature_names = vectorizer.get_feature_names_out()
    row = vector.toarray()[0]

    # индексы отсортированы по убыванию веса TF-IDF
    top_indices = row.argsort()[::-1]

    keywords = []
    for idx in top_indices:
        if row[idx] <= 0:
            break
        keywords.append(feature_names[idx])
        if len(keywords) >= top_n:
            break

    return keywords
