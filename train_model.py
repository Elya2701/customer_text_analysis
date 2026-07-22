# -*- coding: utf-8 -*-
"""
Скрипт обучения моделей для системы анализа текстовых обращений клиентов.

Запуск (Windows PowerShell, из папки проекта, при активном .venv):
    python train_model.py

Что делает скрипт:
    1. читает data/appeals.csv (столбцы: text, category, sentiment);
    2. очищает и нормализует текст;
    3. делит данные на обучающую и тестовую выборки;
    4. обучает TF-IDF векторизатор и две модели scikit-learn
       (классификация категории и классификация тональности);
    5. считает accuracy, precision, recall, F1-score на тестовой выборке;
    6. сохраняет векторизатор и модели в папку models/;
    7. сохраняет текстовый отчёт с метриками в models/metrics_report.txt

Скрипт не использует абсолютных путей: все пути строятся относительно
расположения этого файла через pathlib.Path, поэтому работает независимо
от того, откуда физически запущен проект (в том числе на Windows).
"""
import sys
from pathlib import Path

from src.train import DataValidationError, train_all_models

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "appeals.csv"
MODELS_DIR = BASE_DIR / "models"
METRICS_REPORT_PATH = MODELS_DIR / "metrics_report.txt"


def print_metrics_block(title: str, metrics: dict) -> None:
    print(f"\n--- {title} ---")
    print(f"Accuracy:  {metrics['accuracy']:.3f}")
    print(f"Precision (weighted): {metrics['precision']:.3f}")
    print(f"Recall (weighted):    {metrics['recall']:.3f}")
    print(f"F1-score (weighted):  {metrics['f1']:.3f}")
    print("\nОтчёт по классам:")
    print(metrics["report"])


def write_metrics_report(results: dict) -> None:
    lines = []
    lines.append("Отчёт по метрикам качества моделей")
    lines.append("Система анализа текстовых обращений клиентов")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Всего строк в датасете: {results['n_rows_total']}")
    lines.append(f"Обучающая выборка: {results['n_rows_train']} строк")
    lines.append(f"Тестовая выборка:  {results['n_rows_test']} строк")
    lines.append(f"Количество TF-IDF признаков: {results['n_features']}")
    lines.append("")

    for title, key in (
        ("Классификация категории обращения", "category_metrics"),
        ("Классификация тональности", "sentiment_metrics"),
    ):
        m = results[key]
        lines.append(f"--- {title} ---")
        lines.append(f"Accuracy:  {m['accuracy']:.3f}")
        lines.append(f"Precision (weighted): {m['precision']:.3f}")
        lines.append(f"Recall (weighted):    {m['recall']:.3f}")
        lines.append(f"F1-score (weighted):  {m['f1']:.3f}")
        lines.append("")
        lines.append(m["report"])
        lines.append("")

    METRICS_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    print("=" * 60)
    print("Обучение моделей: система анализа текстовых обращений клиентов")
    print("=" * 60)
    print(f"Файл с данными:   {DATA_PATH}")
    print(f"Папка для моделей: {MODELS_DIR}")

    try:
        results = train_all_models(DATA_PATH, MODELS_DIR)
    except DataValidationError as exc:
        print(f"\n[Ошибка данных] {exc}")
        print("\nПроверьте файл data/appeals.csv и запустите скрипт снова.")
        return 1
    except Exception as exc:  # noqa: BLE001 - хотим понятное сообщение, а не трейсбек
        print(f"\n[Непредвиденная ошибка при обучении] {exc}")
        return 1

    print(f"\nВсего строк в датасете: {results['n_rows_total']}")
    print(f"Обучающая выборка: {results['n_rows_train']} строк")
    print(f"Тестовая выборка:  {results['n_rows_test']} строк")
    print(f"Количество TF-IDF признаков: {results['n_features']}")

    print_metrics_block("Классификация категории обращения", results["category_metrics"])
    print_metrics_block("Классификация тональности", results["sentiment_metrics"])

    write_metrics_report(results)

    print("=" * 60)
    print(f"Модели и векторизатор сохранены в: {MODELS_DIR}")
    print(f"Текстовый отчёт с метриками сохранён: {METRICS_REPORT_PATH}")
    print("Теперь можно запустить приложение командой:")
    print("    streamlit run app.py")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
