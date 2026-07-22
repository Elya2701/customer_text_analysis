# -*- coding: utf-8 -*-
"""
Streamlit-приложение: анализ текстовых обращений клиентов.

Определяет категорию обращения, тональность и ключевые слова с помощью
TF-IDF-векторизации и моделей scikit-learn, обученных скриптом
train_model.py. Перед первым запуском приложения модели нужно обучить:

    python train_model.py
    streamlit run app.py

Интерфейс состоит из двух вкладок:
    1. "Одно обращение"  — анализ текста, введённого вручную.
    2. "Файл CSV"         — анализ нескольких обращений из CSV-файла.

Приложение не должно "падать" из-за отсутствия моделей, пустого текста
или некорректного CSV-файла — все ожидаемые ошибки перехватываются и
показываются пользователю понятным сообщением на русском языке.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import (
    EmptyTextError,
    ModelsNotTrainedError,
    load_artifacts,
    models_exist,
    predict_dataframe,
    predict_single,
)

BASE_DIR = Path(__file__).resolve().parent

CATEGORIES = [
    "техническая проблема",
    "вопрос по оплате",
    "жалоба на обслуживание",
    "запрос информации",
    "предложение по улучшению сервиса",
    "вопрос по доставке",
]

SENTIMENT_LABELS = {
    "положительная": "🟢 Положительная",
    "нейтральная": "🟡 Нейтральная",
    "отрицательная": "🔴 Отрицательная",
}

EXAMPLE_TEXT = "не могу зайти в приложение, опять ошибка какая-то"

st.set_page_config(
    page_title="Анализ обращений клиентов",
    page_icon="",
    layout="wide",
)


@st.cache_resource(show_spinner="Загрузка обученных моделей...")
def get_artifacts():
    """Загружает векторизатор и модели один раз и кэширует их между запусками."""
    return load_artifacts()


def render_sentiment(sentiment: str) -> None:
    """Показывает тональность цветным блоком: зелёный/жёлтый/красный."""
    label = SENTIMENT_LABELS.get(sentiment, sentiment or "—")
    if sentiment == "положительная":
        st.success(label)
    elif sentiment == "отрицательная":
        st.error(label)
    else:
        st.warning(label)


def render_keywords(keywords) -> None:
    if keywords:
        st.write(" ".join(f"`{kw}`" for kw in keywords))
    else:
        st.caption("Ключевые слова не найдены.")


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """
    Читает CSV-файл, загруженный через st.file_uploader.

    Пробует несколько распространённых кодировок по очереди (utf-8-sig,
    utf-8, cp1251), поскольку файлы, сохранённые из Excel на русской
    Windows, не всегда оказываются в UTF-8.
    """
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding)
        except pd.errors.EmptyDataError as exc:
            raise ValueError("Загруженный файл пустой.") from exc
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
    raise ValueError(
        "Не удалось прочитать CSV-файл. Проверьте, что он сохранён в "
        "кодировке UTF-8 и что значения разделены запятыми."
    ) from last_error


def render_single_tab(vectorizer, category_model, sentiment_model) -> None:
    st.subheader("Анализ одного обращения")
    text_input = st.text_area(
        "Введите текст обращения клиента",
        height=120,
        placeholder=f"Например: {EXAMPLE_TEXT}",
    )

    if st.button("Анализировать", type="primary"):
        try:
            result = predict_single(text_input, vectorizer, category_model, sentiment_model)
        except EmptyTextError as exc:
            st.warning(str(exc))
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Категория обращения**")
                st.info(result["category"])
            with col2:
                st.markdown("**Тональность обращения**")
                render_sentiment(result["sentiment"])

            st.markdown("**Ключевые слова**")
            render_keywords(result["keywords"])


def render_batch_tab(vectorizer, category_model, sentiment_model) -> None:
    st.subheader("Анализ нескольких обращений из CSV-файла")
    st.caption(
        "Файл должен содержать колонку **text** с текстами обращений "
        "(рекомендуемая кодировка — UTF-8)."
    )
    uploaded_file = st.file_uploader("Выберите CSV-файл", type=["csv"])

    if uploaded_file is None:
        return

    try:
        data = read_uploaded_csv(uploaded_file)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 — не даём приложению упасть на файле
        st.error(f"Не удалось прочитать файл: {exc}")
        return

    if data.empty:
        st.warning("Загруженный файл не содержит строк с данными.")
        return

    if "text" not in data.columns:
        st.error(
            "В файле отсутствует обязательная колонка **text**. "
            f"Найдены колонки: {', '.join(map(str, data.columns))}."
        )
        return

    with st.spinner("Анализ обращений..."):
        results = predict_dataframe(data, vectorizer, category_model, sentiment_model)

    st.success(f"Обработано обращений: {len(results)}")
    st.dataframe(results, use_container_width=True)

    csv_bytes = results.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Скачать результаты (CSV)",
        data=csv_bytes,
        file_name="appeals_analysis_results.csv",
        mime="text/csv",
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.header("О проекте")
        st.write(
            "Учебный прототип для выпускной квалификационной работы. "
            "Категория и тональность обращения определяются моделями "
            "scikit-learn на основе TF-IDF-признаков."
        )
        st.subheader("Категории обращений")
        for category in CATEGORIES:
            st.markdown(f"- {category}")
        st.caption(
            "Датасет `data/appeals.csv` — синтетический учебный набор "
            "данных без реальной информации о клиентах."
        )
        st.write(

            "Выполнил студент - Kussaiyn Yelaman. "
            "SIIL 2026."

        )


def main() -> None:
    st.title("Система анализа текстовых обращений клиентов")
    st.caption(
        "Определение категории, тональности и ключевых слов обращения "
        "с помощью TF-IDF и классических моделей машинного обучения."
    )

    render_sidebar()

    if not models_exist():
        st.error(
            "⚠️ Обученные модели не найдены.\n\n"
            "Сначала запустите обучение в терминале:\n\n"
            "```\npython train_model.py\n```\n\n"
            "После завершения обучения обновите эту страницу."
        )
        st.stop()

    try:
        vectorizer, category_model, sentiment_model = get_artifacts()
    except ModelsNotTrainedError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001 — прототип: показываем причину, а не падаем
        st.error(f"Не удалось загрузить модели: {exc}")
        st.stop()

    tab_single, tab_batch = st.tabs([" Одно обращение", " Файл CSV"])
    with tab_single:
        render_single_tab(vectorizer, category_model, sentiment_model)
    with tab_batch:
        render_batch_tab(vectorizer, category_model, sentiment_model)


if __name__ == "__main__":
    main()
