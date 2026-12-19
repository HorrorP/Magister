# Самопроверка модуля раннего предупреждения OULAD

Датасет: `data/processed/silence_C_dataset.csv`; обучение: code_presentation начинается с 2013; проверка: 2014; положительный класс: Silence (`target=1`).

Параметры фиксированы: LogisticRegression(C=0.1, class_weight=balanced, max_iter=2000, random_state=42). Гиперпараметры по 2014 не подбирались.

Признаки основной модели: `code_module`, `studied_credits`, `registration_lead_days`, `module_presentation_length`, `total_clicks`, `active_days`, `active_weeks`, `mean_clicks_per_active_day`, `median_clicks_per_active_day`, `weekly_clicks_mean`, `number_of_inactive_days_before_cutoff`, `assessments_available`, `assessments_submitted`, `assessments_missed`, `submission_rate`, `mean_submission_delay`, `late_submission_count`, `clicks_last_7_days`, `clicks_last_14_days`, `active_days_last_14_days`, `clicks_previous_14_days`, `weekly_clicks_std`, `weekly_clicks_trend`, `activity_change`

Основные модели сохранены как `model_week{k}.joblib` без демографических признаков. Полные контрольные модели с суффиксом `_demo.joblib` используются только этим скриптом для сверки с экспериментом 05.

## Метрики и сравнение с experiment_report.md

| cutoff_week | n_train | n_test | positive_test | auc_expected | auc_actual | auc_delta | auc_status | ap_expected | ap_actual | ap_delta | precision_at_20_expected | precision_at_20_actual | precision_at_20_delta | demo_auc | demo_ap | demo_precision_at_20 | coverage | lift | training_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 10777 | 14533 | 518 | 0.863000 | 0.861922 | -0.001078 | PASS | 0.193000 | 0.188532 | -0.004468 | 0.204000 | 0.142308 | -0.061692 | 0.862577 | 0.193306 | 0.203846 | 0.071429 | 3.992582 | 0.104057 |
| 4 | 10652 | 14177 | 691 | 0.867000 | 0.867774 | 0.000774 | PASS | 0.250000 | 0.258832 | 0.008832 | 0.346000 | 0.392308 | 0.046308 | 0.866604 | 0.249901 | 0.346154 | 0.147612 | 8.048837 | 0.049059 |
| 6 | 9923 | 13283 | 648 | 0.859000 | 0.861629 | 0.002629 | PASS | 0.273000 | 0.284255 | 0.011255 | 0.388000 | 0.423077 | 0.035077 | 0.859251 | 0.272806 | 0.388462 | 0.169753 | 8.672424 | 0.058351 |
| 8 | 9905 | 12565 | 787 | 0.849000 | 0.847517 | -0.001483 | PASS | 0.282000 | 0.274416 | -0.007584 | 0.396000 | 0.380769 | -0.015231 | 0.848721 | 0.281501 | 0.396154 | 0.125794 | 6.079244 | 0.053936 |
| 12 | 7677 | 9981 | 474 | 0.869000 | 0.872264 | 0.003264 | PASS | 0.320000 | 0.330640 | 0.010640 | 0.373000 | 0.373077 | 0.000077 | 0.868856 | 0.320334 | 0.373077 | 0.204641 | 7.855867 | 0.089357 |

AUC основной модели сравнивается с эталоном experiment 05 с допуском 0.005. PR-AUC и precision@20 приведены для сопоставления; разности для precision@20 рассчитаны относительно эталона.

## Precision@20 по курс-запускам

| cutoff_week | code_module | code_presentation | observations | selected | positive | precision_at_20 | coverage |
|---|---|---|---|---|---|---|---|
| 2 | AAA | 2014J | 337 | 20 | 4 | 0.150000 | 0.750000 |
| 2 | BBB | 2014B | 1135 | 20 | 70 | 0.250000 | 0.071429 |
| 2 | BBB | 2014J | 1589 | 20 | 56 | 0.050000 | 0.017857 |
| 2 | CCC | 2014B | 1472 | 20 | 35 | 0.200000 | 0.114286 |
| 2 | CCC | 2014J | 1902 | 20 | 31 | 0.000000 | 0.000000 |
| 2 | DDD | 2014B | 980 | 20 | 32 | 0.100000 | 0.062500 |
| 2 | DDD | 2014J | 1388 | 20 | 33 | 0.150000 | 0.090909 |
| 2 | EEE | 2014B | 568 | 20 | 14 | 0.200000 | 0.285714 |
| 2 | EEE | 2014J | 955 | 20 | 22 | 0.100000 | 0.090909 |
| 2 | FFF | 2014B | 1226 | 20 | 30 | 0.100000 | 0.066667 |
| 2 | FFF | 2014J | 1770 | 20 | 27 | 0.050000 | 0.037037 |
| 2 | GGG | 2014B | 643 | 20 | 108 | 0.300000 | 0.055556 |
| 2 | GGG | 2014J | 568 | 20 | 56 | 0.200000 | 0.071429 |
| 4 | AAA | 2014J | 336 | 20 | 5 | 0.150000 | 0.600000 |
| 4 | BBB | 2014B | 1039 | 20 | 59 | 0.700000 | 0.237288 |
| 4 | BBB | 2014J | 1617 | 20 | 91 | 0.400000 | 0.087912 |
| 4 | CCC | 2014B | 1417 | 20 | 103 | 0.400000 | 0.077670 |
| 4 | CCC | 2014J | 1916 | 20 | 74 | 0.250000 | 0.067568 |
| 4 | DDD | 2014B | 961 | 20 | 49 | 0.550000 | 0.224490 |
| 4 | DDD | 2014J | 1374 | 20 | 41 | 0.550000 | 0.268293 |
| 4 | EEE | 2014B | 560 | 20 | 23 | 0.350000 | 0.304348 |
| 4 | EEE | 2014J | 946 | 20 | 29 | 0.400000 | 0.275862 |
| 4 | FFF | 2014B | 1221 | 20 | 49 | 0.500000 | 0.204082 |
| 4 | FFF | 2014J | 1759 | 20 | 38 | 0.200000 | 0.105263 |
| 4 | GGG | 2014B | 530 | 20 | 73 | 0.350000 | 0.095890 |
| 4 | GGG | 2014J | 501 | 20 | 57 | 0.300000 | 0.105263 |
| 6 | AAA | 2014J | 307 | 20 | 6 | 0.150000 | 0.500000 |
| 6 | BBB | 2014B | 1037 | 20 | 81 | 0.250000 | 0.061728 |
| 6 | BBB | 2014J | 1416 | 20 | 76 | 0.350000 | 0.092105 |
| 6 | CCC | 2014B | 1279 | 20 | 86 | 0.600000 | 0.139535 |
| 6 | CCC | 2014J | 1787 | 20 | 99 | 0.450000 | 0.090909 |
| 6 | DDD | 2014B | 882 | 20 | 36 | 0.400000 | 0.222222 |
| 6 | DDD | 2014J | 1322 | 20 | 32 | 0.500000 | 0.312500 |
| 6 | EEE | 2014B | 552 | 20 | 36 | 0.600000 | 0.333333 |
| 6 | EEE | 2014J | 931 | 20 | 26 | 0.650000 | 0.500000 |
| 6 | FFF | 2014B | 1137 | 20 | 37 | 0.500000 | 0.270270 |
| 6 | FFF | 2014J | 1675 | 20 | 46 | 0.250000 | 0.108696 |
| 6 | GGG | 2014B | 473 | 20 | 34 | 0.400000 | 0.235294 |
| 6 | GGG | 2014J | 485 | 20 | 53 | 0.400000 | 0.150943 |
| 8 | AAA | 2014J | 323 | 20 | 40 | 0.600000 | 0.300000 |
| 8 | BBB | 2014B | 990 | 20 | 43 | 0.400000 | 0.186047 |
| 8 | BBB | 2014J | 1486 | 20 | 242 | 0.400000 | 0.033058 |
| 8 | CCC | 2014B | 1083 | 20 | 44 | 0.350000 | 0.159091 |
| 8 | CCC | 2014J | 1501 | 20 | 51 | 0.350000 | 0.137255 |
| 8 | DDD | 2014B | 858 | 20 | 52 | 0.400000 | 0.153846 |
| 8 | DDD | 2014J | 1241 | 20 | 38 | 0.500000 | 0.263158 |
| 8 | EEE | 2014B | 494 | 20 | 23 | 0.350000 | 0.304348 |
| 8 | EEE | 2014J | 871 | 20 | 22 | 0.350000 | 0.318182 |
| 8 | FFF | 2014B | 1133 | 20 | 73 | 0.550000 | 0.150685 |
| 8 | FFF | 2014J | 1641 | 20 | 107 | 0.500000 | 0.093458 |
| 8 | GGG | 2014B | 494 | 20 | 27 | 0.150000 | 0.111111 |
| 8 | GGG | 2014J | 450 | 20 | 25 | 0.050000 | 0.040000 |
| 12 | AAA | 2014J | 229 | 20 | 3 | 0.000000 | 0.000000 |
| 12 | BBB | 2014B | 984 | 20 | 130 | 0.700000 | 0.107692 |
| 12 | BBB | 2014J | 807 | 20 | 13 | 0.200000 | 0.307692 |
| 12 | CCC | 2014B | 915 | 20 | 34 | 0.450000 | 0.264706 |
| 12 | CCC | 2014J | 1095 | 20 | 26 | 0.200000 | 0.153846 |
| 12 | DDD | 2014B | 768 | 20 | 55 | 0.650000 | 0.236364 |
| 12 | DDD | 2014J | 910 | 20 | 16 | 0.400000 | 0.500000 |
| 12 | EEE | 2014B | 434 | 20 | 22 | 0.500000 | 0.454545 |
| 12 | EEE | 2014J | 701 | 20 | 21 | 0.200000 | 0.190476 |
| 12 | FFF | 2014B | 986 | 20 | 40 | 0.300000 | 0.150000 |
| 12 | FFF | 2014J | 1261 | 20 | 18 | 0.250000 | 0.277778 |
| 12 | GGG | 2014B | 518 | 20 | 51 | 0.450000 | 0.176471 |
| 12 | GGG | 2014J | 373 | 20 | 45 | 0.550000 | 0.244444 |

Precision@20 — доля Silence среди выбранных top-20 для каждого курс-запуска; охват — доля всех Silence этого запуска, попавшая в список. Сводные precision, охват и lift рассчитаны по объединению top-20 списков.

## Контрольные модели с демографическими признаками

Эти модели сохранены с суффиксом `_demo.joblib`, не используются приложением и нужны только для подтверждения воспроизводимости первоначального эксперимента 05.

| cutoff_week | AUC, experiment 05 | AUC, demo-модель | разность AUC | PR-AUC, experiment 05 | PR-AUC, demo-модель | precision@20, experiment 05 | precision@20, demo-модель |
|---|---|---|---|---|---|---|---|
| 2 | 0.863000 | 0.862577 | -0.000423 | 0.193000 | 0.193306 | 0.204000 | 0.203846 |
| 4 | 0.867000 | 0.866604 | -0.000396 | 0.250000 | 0.249901 | 0.346000 | 0.346154 |
| 6 | 0.859000 | 0.859251 | 0.000251 | 0.273000 | 0.272806 | 0.388000 | 0.388462 |
| 8 | 0.849000 | 0.848721 | -0.000279 | 0.282000 | 0.281501 | 0.396000 | 0.396154 |
| 12 | 0.869000 | 0.868856 | -0.000144 | 0.320000 | 0.320334 | 0.373000 | 0.373077 |

Автоматическая сверка контрольной модели с эталонными AUC, PR-AUC и precision@20 использует допуск 0.002.

## Корреляции признаков в обучающей выборке, cutoff=2

Корреляции Пирсона рассчитаны по complete pairs среди наблюдений 2013 года; они приведены для диагностики дублирующейся информации.

| cutoff_week | признак 1 | признак 2 | n | корреляция Пирсона |
|---|---|---|---|---|
| 2 | active_days | active_days_last_14_days | 10777 | 1.000000 |
| 2 | active_days | number_of_inactive_days_before_cutoff | 10777 | -1.000000 |

## Автоматические проверки

| check | status |
|---|---|
| no duplicate observation units | PASS |
| no forbidden model features | PASS |
| primary models exclude all five demographic features | PASS |
| score does not use target | PASS |
| explain reconstructs decision_function within 1e-6 | PASS |
| explain uses only primary features | PASS |
| week 2: demo model reproduces experiment 05 | PASS |
| week 2: demo model uses full feature set | PASS |
| week 2: primary AUC within 0.005 of experiment 05 | PASS |
| week 2: forbidden feature check | PASS |
| week 2: score ignores target | PASS |
| week 2: explanation reconstructs logit | PASS |
| week 2: explanation excludes demographics | PASS |
| week 4: demo model reproduces experiment 05 | PASS |
| week 4: demo model uses full feature set | PASS |
| week 4: primary AUC within 0.005 of experiment 05 | PASS |
| week 4: forbidden feature check | PASS |
| week 4: score ignores target | PASS |
| week 4: explanation reconstructs logit | PASS |
| week 4: explanation excludes demographics | PASS |
| week 6: demo model reproduces experiment 05 | PASS |
| week 6: demo model uses full feature set | PASS |
| week 6: primary AUC within 0.005 of experiment 05 | PASS |
| week 6: forbidden feature check | PASS |
| week 6: score ignores target | PASS |
| week 6: explanation reconstructs logit | PASS |
| week 6: explanation excludes demographics | PASS |
| week 8: demo model reproduces experiment 05 | PASS |
| week 8: demo model uses full feature set | PASS |
| week 8: primary AUC within 0.005 of experiment 05 | PASS |
| week 8: forbidden feature check | PASS |
| week 8: score ignores target | PASS |
| week 8: explanation reconstructs logit | PASS |
| week 8: explanation excludes demographics | PASS |
| week 12: demo model reproduces experiment 05 | PASS |
| week 12: demo model uses full feature set | PASS |
| week 12: primary AUC within 0.005 of experiment 05 | PASS |
| week 12: forbidden feature check | PASS |
| week 12: score ignores target | PASS |
| week 12: explanation reconstructs logit | PASS |
| week 12: explanation excludes demographics | PASS |

## Время обучения и версии

Обучение пяти основных моделей: 0.530 с; пяти контрольных demo-моделей: 0.883 с.

| компонент | версия |
|---|---|
| Python | 3.9.6 |
| pandas | 2.2.3 |
| numpy | 1.26.4 |
| scikit-learn | 1.6.1 |
| streamlit | 1.50.0 |

Основные модели: `module/models/model_week{k}.joblib`; контрольные: `module/models/model_week{k}_demo.joblib`. Источник `data/processed/` открыт только для чтения.
