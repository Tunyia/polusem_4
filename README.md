# Поиск аномальных респондентов в активности поисковых запросов
# Полусеместровый контроль 4

## Запуск

Из корня репозитория (после подготовки `input_data/`, см. ниже):

```bash
pip install -r requirements.txt
python solution_Ченцов_Артемий_Михайлович_ШЦТ-111.py
```

## Входные данные

Перед первым запуском скопируйте из `data_train` папки `month=*` в `input_data/` в корне проекта.
Папку `data_train/examples` **не копировать**.

Скрипт читает только `input_data/month=*/*.parquet`. Без этих файлов запуск завершится ошибкой.


## Алгоритм (кратко)

Двухэтапный робастный метод на уровне бренда-дня:

1. Агрегация `daily_ots = Weight × count_rows` по `(SubjectID, BrandID, CategoryDelivery, researchdate)`
2. Признаки: `share`, `deviation`, `robust_z` (Hampel/MAD с нижней границей), `persistence` (уникальные дни), `is_event`
3. Статистический фильтр: `robust_z > 3.5` и `deviation > 2` (ужесточено в дни всплеска бренда-категории)
4. Подтверждение: составной `score > 0.94`
5. Каскадное удаление: `(SubjectID, researchdate)` → Weight = 0 за весь день

Подробное описание — в [ALGORITHM.md](ALGORITHM.md).

## Выходные файлы (`output/`)

| Файл | Описание |
|------|----------|
| `anomalies.csv` | SubjectID, researchdate — пары для удаления |
| `anomaly_reasons.csv` | Причины по каждому бренду-триггеру |
| `querytext_example.csv` | QueryText для первого аномального респондента |
| `plots/total_ots_before_after.png` | OTS по дням до/после |
| `plots/category_ots_change.png` | % изменения OTS по CategoryDelivery |
| `plots/daily_anomaly_count.png` | Число аномальных респондентов по дням |

## Дополнительная аналитика (п. 8.2)

В `solution_Ченцов_Артемий_Михайлович_ШЦТ-111.py` есть функции для графиков до/после по демографии, ресурсам, категориям и по бренду. Чтобы построить их при запуске, установите в начале файла:

```python
RUN_EXTRA_ANALYTICS = True
```

## Структура проекта

```
├── solution_Ченцов_Артемий_Михайлович_ШЦТ-111.py
├── ALGORITHM.md
├── README.md
├── requirements.txt
├── input_data/          # month=* из data_train (обязательно перед запуском)
└── output/              # создаётся при запуске
```

## Схема потока

```
parquet (month=*)
  → фильтр BrandinDelivery = 1
  → daily_ots по респондент/бренд/день
  → share, deviation, robust_z (Hampel)
  → is_event (всплеск бренда ×3)
  → persistence, score
  → stat_gate + score confirm
  → anomalies.csv + anomaly_reasons.csv + графики
```
