# Qlik SSE ETS Forecast (statsmodels)

Плагин реализует прогнозирование временного ряда на базе `statsmodels` ETSModel
и предназначен для работы в Qlik SSE.

## Функции
1. `ETSForecastNext(date, value, seasonal_periods)`  
   Тип: Aggregation  
   Возвращает прогноз на следующий месяц (одно число).

2. `ETSForecastTable(date, value, seasonal_periods, horizon)`  
   Тип: Tensor  
   Возвращает таблицу из `horizon` строк: `Date`, `Forecast`.

3. `ETSSeasonality(date, value, start_date, end_date, min_density)`  
   Тип: Aggregation  
   Возвращает длину сезона (целое число) с помощью FFT‑анализа.

4. `ETSSeasonalityETS(date, value, start_date, end_date, min_density)`  
   Тип: Aggregation  
   Возвращает длину сезона через ETS‑подбор по AICc/AIC (ближе к Excel).

Параметры `seasonal_periods` и `horizon` можно передавать как `NULL()` — тогда
используются значения по умолчанию.

## Обработка данных (обязательно)
1. Входные даты приводятся к первому числу месяца (`YYYY-MM-01`).
2. Ряд индексируется по месяцам (`MS`).
3. Пропуски заполняются интерполяцией по времени и `ffill/bfill` на краях
   (интерполяция уменьшает ступенчатые скачки, которые даёт чистый ffill).
4. `NULL` значения отбрасываются.

## Логика прогнозирования
Используется:
```
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
```
Параметры:
- `trend='add'`
- `seasonal='add'` (если сезонность включена)
- `seasonal_periods=12` (по умолчанию)

### Авто‑сезонность (как в Excel)
Если `seasonal_periods` не задан:
- при длине ряда >= 24 наблюдений -> `seasonal_periods = 12`
- иначе сезонность отключается

Если данных меньше двух сезонных циклов, сезонность отключается автоматически.

## Логика ETSSeasonality (FFT)
Функция `ETSSeasonality` определяет длину сезона **спектральным методом (FFT)**.

Шаги:
1. Преобразуем ряд в месячный (`MS`) и заполняем пропуски интерполяцией.
   Границы ряда берутся из `start_date`/`end_date` (если переданы),
   иначе используются минимальная и максимальная даты в данных.
2. Убираем линейный тренд, чтобы он не доминировал в спектре.
3. Строим спектр мощности (FFT) и ищем доминирующий период среди 2..12
   (только если в ряду есть минимум `2*period` наблюдений).
4. Возвращаем период с максимальной мощностью.
5. Если данных недостаточно, плотность данных ниже порога или период не
   определён — возвращаем `0`.

Параметры:
- `start_date`, `end_date` — фиксируют окно анализа помесячно.
- `min_density` — порог плотности (доля месяцев с данными в окне).
  По умолчанию `0.3` (30%).

Почему может отличаться от Excel:
- Excel использует собственные внутренние эвристики и оптимизацию.
- При большом числе пропусков результаты могут отличаться из‑за интерполяции.

## Логика ETSSeasonalityETS (AICc)
Функция `ETSSeasonalityETS` определяет сезонность через ETS‑модели:
1. Строит базовую модель без сезонности.
2. Строит сезонные модели для периодов 2..12 (при наличии 2 циклов).
3. Выбирает модель с минимальным AICc (или AIC).
4. Если базовая модель лучше — возвращает `0`.

## Краткие определения (ETS, AIC/AICc, FFT) и различия
**ETS (Error‑Trend‑Seasonal)**  
Семейство моделей экспоненциального сглаживания. Компоненты:
ошибка (E), тренд (T), сезонность (S). Мы используем аддитивный тренд
и (при необходимости) аддитивную сезонность, что хорошо подходит для
рядов, где сезонные колебания имеют примерно одинаковую амплитуду.

**AIC / AICc**  
Информационные критерии качества модели. Они балансируют качество
подгонки и сложность. Меньше — лучше.  
AICc — это AIC с поправкой на малые выборки и предпочтительнее, когда
ряд короткий (например, 24–36 точек).

**FFT (быстрое преобразование Фурье)**  
Спектральный метод, который показывает, какие периодичности сильнее всего
присутствуют в сигнале. Мы используем FFT, чтобы найти доминирующий период
между 2 и 12 месяцами.

**Как они различаются:**
- ETS + AICc подбирает сезонность через качество прогноза (модельный подход).
- FFT ищет «самую сильную» периодичность напрямую в данных (спектральный подход).
- ETS чувствителен к допущениям модели, FFT — к шуму и интерполяции.

### Обработка ошибок
Если данных меньше 3 точек -> возвращается `NULL` (NaN).  
Если модель не сходится -> используется наивный прогноз (последнее значение).

## Примеры использования в Qlik
Замените `SSE_SEASONALITY` на имя вашего плагина.

Скалярный прогноз (следующий месяц):
```qvs
ForecastNextTable:
LOAD
  Product,
  SSE_SEASONALITY.ETSForecastNext(MonthStart(DateField), ValueField, NULL()) AS ForecastNext
RESIDENT Fact
GROUP BY Product;
```

Табличный прогноз (12 месяцев):
```qvs
ForecastTable:
LOAD
  Date,
  Forecast
EXTENSION SSE_SEASONALITY.ETSForecastTable(MonthStart(DateField), ValueField, NULL(), 12);
```

Определение сезонности (FFT):
```qvs
SeasonalityTable:
LOAD
  Product,
  SSE_SEASONALITY.ETSSeasonality(
    MonthStart(DateField),
    ValueField,
    Date#('2024-01-01', 'YYYY-MM-DD'),
    Date#('2025-12-01', 'YYYY-MM-DD'),
    0.3
  ) AS Seasonality
RESIDENT Fact
GROUP BY Product;
```

Определение сезонности (ETS/AICc):
```qvs
SeasonalityTableETS:
LOAD
  Product,
  SSE_SEASONALITY.ETSSeasonalityETS(
    MonthStart(DateField),
    ValueField,
    Date#('2024-01-01', 'YYYY-MM-DD'),
    Date#('2025-12-01', 'YYYY-MM-DD'),
    0.3
  ) AS Seasonality
RESIDENT Fact
GROUP BY Product;
```

## Сравнение с Excel (37k+ строк)
Есть утилита `compare_seasonality.py`, которая:
- читает Excel/CSV;
- вычисляет сезонность по выбранному методу (`fft` или `ets`);
- считает расхождения с колонкой Excel.

Пример:
```
python compare_seasonality.py \
  --input "c:\\path\\seasonality.xlsx" \
  --sheet "Sheet1" \
  --excel_col "СЕЗОННОСТЬ" \
  --method fft \
  --start_date 2024-01-01 \
  --end_date 2025-12-01 \
  --min_density 0.3 \
  --output comparison_output.csv
```

Метрики:
- `Exact match %`: доля точных совпадений Python vs Excel.
- `Relaxed match %`: доля совпадений при условии, что `Python=1` эквивалентен `Excel=0`.
- `Max absolute difference`: максимальное абсолютное расхождение.
- `Mean absolute difference (mismatches only)`: среднее расхождение только по несовпадениям.

## Запуск
1. Установить зависимости:
   `pip install -r requirements.txt`
2. Запустить сервер:
   `python __main__.py --port 50053`

TLS:
`python __main__.py --port 50053 --pem_dir <path-to-certs>`
