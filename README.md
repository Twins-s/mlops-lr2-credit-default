# MLOps: Default of Credit Card Clients

Лабораторные работы по курсу «Технологии MLOps». **Вариант 6**: набор
[Default of Credit Card Clients (UCI)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
Задача — бинарная классификация: допустит ли клиент тайваньского банка дефолт
по кредитной карте в следующем месяце. 30 000 клиентов, 23 признака:
лимит, пол, образование, семейное положение, возраст, статусы платежей,
суммы счетов и платежей за апрель–сентябрь 2005 г. Доля дефолтов — 22 %.

Поток данных для ЛР4 — **клиенты с высоким кредитным лимитом**
(`LIMIT_BAL > 300 000` NT$, 15 % набора). В обучающие версии данных они не входят.

## ЛР1. Воспроизводимый проект: данные и пайплайн

### Структура

```
├── src/                     пакет с кодом; каждый этап — python -m src.<этап>
│   ├── download.py          загрузка исходного набора UCI в data/external/
│   ├── ingest.py            срез из источника -> data/raw/credit.csv (версии данных)
│   ├── schema.py            схема исходных данных (Pandera)
│   ├── prepare.py           этап prepare: проверка схемы, разбиение
│   ├── featurize.py         этап featurize: очистка категорий, агрегаты платежей
│   ├── train.py             этап train: обучение модели из params.yaml
│   ├── evaluate.py          этап evaluate: метрики, кривая ROC, порог допуска
│   ├── tracking.py          MLflow (включается переменной MLFLOW_TRACKING_URI, с ЛР2)
│   └── utils.py
├── data/                    raw/ под DVC; processed/, features/ — выходы этапов; external/ — вне Git и DVC
├── models/                  model.joblib — выход этапа train (под DVC)
├── reports/                 metrics.json, plots/roc.csv, сравнения
├── notebooks/               lr1_data_and_pipeline.ipynb — рабочий ноутбук
├── scripts/                 dvc_push.py, check_reproducibility.py, compare_configs.py
├── experiments/             конфигурации для сравнения (переопределения params.yaml)
├── tests/
├── params.yaml              все параметры пайплайна
├── dvc.yaml, dvc.lock       описание пайплайна и зафиксированные хеши
├── pyproject.toml, uv.lock  зависимости (группа dev) и точные версии
└── .pre-commit-config.yaml  ruff-check, ruff-format, check-added-large-files (1 МБ), check-yaml, detect-private-key
```

### Хранилище данных

Регистрация на DagsHub закрыта, поэтому S3-хранилище DagsHub заменено публичным
репозиторием-хранилищем [`Twins-s/mlops-dvc-storage`](https://github.com/Twins-s/mlops-dvc-storage)
со стандартной раскладкой удалённого хранилища DVC (`files/md5/…`).

| Remote | Где записан | Адрес | Назначение |
|---|---|---|---|
| `storage` (по умолчанию) | `.dvc/config` — в Git | `https://raw.githubusercontent.com/Twins-s/mlops-dvc-storage/main` | `dvc pull`, `dvc status -c` — без токена |
| `storage-push` | `.dvc/config.local` — **не** в Git | путь к локальному клону хранилища | `dvc push` |

Принцип тот же, что с ключами DagsHub: общий адрес — в коммите, всё
машинно-зависимое и секретное — только через `--local`. Запись делает
`python scripts/dvc_push.py`: `dvc push -r storage-push` в клон, затем `git push`
клона. В Colab клон создаётся автоматически, токен берётся из секретов `GITHUB_USER` / `GITHUB_TOKEN`.

### Как воспроизвести

**Google Colab** (так же выполняется ноутбук `notebooks/lr1_data_and_pipeline.ipynb`):

```python
!git clone -q https://github.com/Twins-s/mlops-lr1-credit-default.git
%cd mlops-lr1-credit-default
!pip install -q uv
!uv export --frozen --no-hashes --no-emit-project -o /content/requirements.lock.txt
!pip install -q -r /content/requirements.lock.txt
!dvc pull          # данные и выходы этапов из хранилища
!dvc repro         # Data and pipelines are up to date.
!dvc metrics show
```

**Локально** (нужен только [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Twins-s/mlops-lr1-credit-default.git
cd mlops-lr1-credit-default
uv sync --frozen                 # окружение строго по uv.lock, включая группу dev
uv run pre-commit install
uv run dvc pull
uv run dvc repro
uv run dvc metrics show
```

Чтобы пересчитать всё с исходных данных: `uv run dvc repro -f`.
Чтобы сделать срез заново из первоисточника: `python -m src.download && python -m src.ingest --until-id 30000`.

### Пайплайн

| Этап | Вход | Выход | Что делает |
|---|---|---|---|
| prepare | `data/raw/credit.csv` | `data/processed/{train,test}.csv` | проверка схемы Pandera, удаление дублей ID, стратифицированное разбиение 80/20 |
| featurize | `data/processed/*.csv` | `data/features/*.csv` | удаление ID, сведение редких кодов EDUCATION/MARRIAGE, агрегаты: макс. просрочка, число просрочек, загрузка лимита, доля оплаты |
| train | `data/features/train.csv` | `models/model.joblib` | модель из `params.yaml` (в ЛР1 — GradientBoosting 200/3/20, lr 0.05; по итогам ЛР2 — RandomForest 300/10/20) |
| evaluate | модель и тест | `reports/metrics.json`, `reports/plots/roc.csv` | ROC AUC, PR AUC, F1, precision, recall, accuracy; ошибка, если ROC AUC < 0.70 |

```
 +-------------------------+
 | data\raw\credit.csv.dvc |
 +-------------------------+
              *
         +---------+
         | prepare |
         +---------+
              *
        +-----------+
        | featurize |
        +-----------+
         **        **
+-------+            *
| train |          **
+-------+        **
         **    **
        +----------+
        | evaluate |
        +----------+
```

Повторный `dvc repro` ничего не пересчитывает:

```
'data\raw\credit.csv.dvc' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'featurize' didn't change, skipping
Stage 'train' didn't change, skipping
Stage 'evaluate' didn't change, skipping
Data and pipelines are up to date.
```

### Версии данных и метрики

В наборе нет даты, но клиенты пронумерованы (ID). Новая порция данных — это следующий
диапазон ID: `python -m src.ingest --until-id N`.

| Версия | Тег | Срез | Строк | Тест, строк | ROC AUC | PR AUC | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| v1 | `data-id15000` | ID 1–15000 | 12 713 | 2 543 | 0.7628 | 0.5499 | 0.4505 | 0.8081 |
| v2 (текущая) | `data-id30000` | ID 1–30000 | 25 437 | 5 088 | **0.7789** | 0.5745 | 0.4775 | 0.8103 |

Рост ROC AUC на v2 объясняется удвоением обучающей выборки, а не улучшением модели:
код и параметры обеих версий одинаковы.

Сценарий смены версии:

```bash
python -m src.ingest --until-id 30000            # новая порция
dvc add data/raw/credit.csv && dvc repro
python scripts/dvc_push.py                       # dvc push — всегда раньше git push
git add -A && git commit -m "ЛР1: данные v2" && git tag data-id30000
git push origin main --follow-tags

git checkout data-id15000 && dvc checkout && dvc repro   # возврат к v1
#   -> 'Data and pipelines are up to date.', roc_auc 0.7628 — как было
git checkout main && dvc checkout                        # обратно на v2, roc_auc 0.7789
```

Без `dvc checkout` в рабочем каталоге остались бы данные v2 при коде и метафайлах v1.
На чистом клоне в локальном кеше есть только текущая версия, поэтому перед переключением
выполняется `dvc fetch --all-tags` (или `dvc pull` вместо `dvc checkout`).

### Дополнительные задания

**Настраиваемое разбиение** (`data.split`) и **вторая модель** (`train.model`) сравниваются
без изменения кода: `python scripts/compare_configs.py` прогоняет конфигурации из
`experiments/lr1_variants.yaml` во временных копиях проекта (данные v2):

| Конфигурация | Переопределения | ROC AUC | PR AUC | F1 | Accuracy |
|---|---|---|---|---|---|
| stratified (база) | — | 0.7789 | 0.5745 | 0.4775 | 0.8103 |
| random | `data.split=random` | 0.7796 | 0.5669 | 0.4693 | 0.8048 |
| ordered (по ID) | `data.split=ordered` | 0.7942 | 0.5869 | 0.4804 | 0.8176 |
| RandomForest 300/10/20 | `train.model=random_forest …` | 0.7800 | 0.5715 | 0.4617 | 0.8052 |
| LogisticRegression C=1 | `train.model=logistic_regression` | 0.7533 | 0.5245 | 0.4166 | 0.7980 |

*Разбиение.* В этом наборе нет оси времени: все клиенты описаны за один и тот же период
(апрель–сентябрь 2005 г.), поэтому утечки «из будущего», как у данных с датой, здесь нет.
Случайное и стратифицированное разбиения дают одинаковый ROC AUC (разница 0.0007).
Стандартная ошибка ROC AUC на 5 тыс. объектов около 0.007, так что эта разница —
шум. Стратификация нужна для стабильности: доля дефолтов в обучении и тесте
одинакова (23.7 %), и метрики разных прогонов сравнимы. Разбиение «по порядку ID»
(аналог разбиения по времени: тест — последние поступившие клиенты) даёт +0.015.
Это не заслуга модели, а другой состав теста: среди последних ID дефолтов меньше
(22.8 % против 23.9 % в обучении), и такие клиенты разделяются легче. Значит,
метрика на одном разбиении зависит от того, какие клиенты попали в тест. Поэтому
модели сравниваются только на одном и том же разбиении.

*Модели.* Бустинг и случайный лес почти равны по ROC AUC (0.779 и 0.780), но у бустинга
выше PR AUC и F1, то есть он лучше находит именно дефолты. Логистическая регрессия
на 0.025 хуже: зависимость от статусов платежей нелинейная. Базовой оставлен бустинг,
а подбор гиперпараметров — тема ЛР2.

**Проверка воспроизводимости:** `python scripts/check_reproducibility.py` дважды
выполняет пайплайн с нуля и сравнивает метрики между собой и с `reports/metrics.json`:

```
прогон 1: {'roc_auc': 0.7789, 'pr_auc': 0.5745, 'f1': 0.4775, ...}
прогон 2: {'roc_auc': 0.7789, 'pr_auc': 0.5745, 'f1': 0.4775, ...}
воспроизводимо: метрики совпадают с допуском 1e-06
```

### Где смотреть метрики

* `reports/metrics.json` — метрики текущей версии (`dvc metrics show`, `dvc metrics diff data-id15000`);
* `reports/plots/roc.csv` — кривая ROC (`dvc plots show`);
* `reports/lr1_comparison.md` — сравнение конфигураций.

### Заметки о переносимости

* `.gitattributes` фиксирует окончания строк LF, а этапы пишут CSV и JSON с LF.
  Иначе на Windows хеши файлов в `dvc.lock` отличались бы от хешей в Linux (Colab, CI).
* Хук pre-commit на Windows, если путь к проекту содержит кириллицу, нужно запускать
  при активированном окружении (`.venv\Scripts` в `PATH`).

## ЛР2. Эксперименты и реестр моделей

Рабочий ноутбук: [`notebooks/lr2_experiments_and_registry.ipynb`](notebooks/lr2_experiments_and_registry.ipynb)
(выполнен с чистого клона, сдача — тег `lr2`).

### Сервер MLflow

Регистрация на DagsHub закрыта, поэтому вместо встроенного в DagsHub сервера используется
собственный `mlflow server` (бэкенд SQLite, каталог артефактов, адрес `http://127.0.0.1:5050`):

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts \
              --host 127.0.0.1 --port 5050
export MLFLOW_TRACKING_URI=http://127.0.0.1:5050
```

Код от сервера не зависит. Трекинг включается самим фактом наличия `MLFLOW_TRACKING_URI`;
пока переменная не задана, этапы работают как в ЛР1. В Colab без сервера ноутбук сам заводит
локальное хранилище `sqlite:////content/mlflow.db`, и весь сценарий выполняется так же.
При появлении сервера (DagsHub или любой другой) достаточно задать секреты
`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.

* Эксперимент: `credit-default` (`mlflow.experiment` в `params.yaml`), http://127.0.0.1:5050/#/experiments/1
* Модель в реестре: `credit-default-classifier` (`mlflow.model_name`), основная метрика — `roc_auc`.

### Жизненный цикл запуска

* **train** (`src/tracking.py`) открывает запуск с именем вида `random_forest-300/10/20` и пишет параметры раздела `train`,
  теги `git_commit` и `data_md5` (связь с версией кода и данных DVC) и модель с сигнатурой
  (`infer_signature`: вход — 28 признаков, выход — вероятность дефолта), примером входа и явным
  списком зависимостей (`scikit-learn`, `pandas`, `cloudpickle` с точными версиями, формат
  `cloudpickle`). Идентификатор запуска сохраняется в `reports/run_id.txt`.
* **evaluate** открывает **тот же** запуск по `run_id` и дописывает метрики.

В итоге получается один запуск со всеми сведениями.

### Серия экспериментов

`python scripts/run_experiments.py` выполняет `dvc repro -f` для каждой конфигурации из
`experiments/lr2_grid.yaml` (меняется только раздел `train` в `params.yaml`, код не трогается)
и в конце возвращает `params.yaml` к исходному виду. Флаг `-f` нужен, чтобы уже считавшаяся
конфигурация всё равно дала новый запуск. Данные — v2 (25 437 клиентов), тест — 5 088.

| № | Модель | Деревья / глубина / лист | roc_auc | pr_auc | f1 | precision | recall | accuracy | Время, с | run_id |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | logistic_regression | C=1.0, class_weight=none | 0.7533 | 0.5245 | 0.4166 | 0.6601 | 0.3043 | 0.798 | 20 | `80253703` |
| **2** | **random_forest** | **300 / 10 / 20** | **0.78** | **0.5715** | **0.4617** | **0.6693** | **0.3524** | **0.8052** | **20** | **`f3d01642`** |
| 3 | random_forest | 600 / 16 / 5 | 0.7743 | 0.5688 | 0.4582 | 0.6635 | 0.3499 | 0.8039 | 26 | `5f21a4df` |
| 4 | gradient_boosting | 200 / 3 / 20, lr=0.05 | 0.7789 | 0.5745 | 0.4775 | 0.688 | 0.3657 | 0.8103 | 29 | `75e7ae5d` |
| 5 | gradient_boosting | 400 / 4 / 50, lr=0.03 | 0.7786 | 0.5722 | 0.4695 | 0.6723 | 0.3607 | 0.8068 | 48 | `f57f9c0c` |
| 6 | gradient_boosting | 800 / 6 / 5, lr=0.1 | 0.7465 | 0.5314 | 0.4545 | 0.6027 | 0.3648 | 0.7925 | 114 | `69e314a8` |
| 7 | hist_gradient_boosting | 300 / 5 / 40, lr=0.05 | 0.7718 | 0.5645 | 0.4674 | 0.6782 | 0.3566 | 0.8074 | 16 | `ebe1edff` |

![Все запуски эксперимента credit-default](reports/figures/mlflow_runs.png)

![Сравнение запусков в MLflow](reports/figures/mlflow_compare.png)

**Выводы.**
* Ансамбли деревьев выигрывают у логистической регрессии около 0.025 ROC AUC: зависимость
  от статусов платежей нелинейная (риск резко растёт с двухмесячной просрочки).
* Лучшие конфигурации — умеренно сложные: RandomForest 300/10/20 (0.7800) и
  GradientBoosting 200/3/20 (0.7789). Разница между ними 0.001 — в пределах статистического шума.
  У бустинга выше F1 и PR AUC, у леса чуть выше ROC AUC.
* Наращивание сложности вредит: лес 600/16/5 хуже леса 300/10/20, а бустинг 800/6/5 с
  `lr = 0.1` переобучается (0.7465) и считается в 4 раза дольше. Мелкие листья
  (`min_samples_leaf = 5`) на зашумлённых данных кредитной истории запоминают шум.
* По правилу (основная метрика `roc_auc`) выбран **RandomForest 300/10/20**. Его параметры закреплены
  в `params.yaml` коммитом «ЛР2: лучшие параметры серии экспериментов в params.yaml».

### Optuna (дополнительное задание)

`python scripts/tune_optuna.py --trials 30` подбирает HistGradientBoosting по ROC AUC на 3-кратной
кросс-валидации **обучающей** выборки (тест в подборе не участвует). Каждое из 30 испытаний —
отдельный вложенный запуск под родительским запуском `optuna-hist_gradient_boosting`
(тег `kind = optuna-trial`, метрика `cv_roc_auc`).

Лучшее испытание (№ 26): `n_estimators = 400`, `max_depth = 3`, `min_samples_leaf = 98`,
`learning_rate = 0.0184`, CV ROC AUC = 0.7803. Пять лучших испытаний различаются меньше чем
на 0.0002: поверхность качества пологая, а предел для этих признаков — около 0.78.

На тесте кандидат Optuna показал ROC AUC = 0.7780 (PR AUC 0.5734, F1 0.4670, precision 0.6951).
Это не лучше champion (0.7800), поэтому по правилу он остался версией 2 без алиаса.
Подбор на кросс-валидации не переносится на тест «один в один»: разница в 0.002 — шум.

### Реестр: champion и challenger

Продвижение — правило, а не ручное решение: `python -m src.registry promote` переставляет
`champion` на `challenger`, только если у того выше `roc_auc`.

```
$ python -m src.registry register
registry   зарегистрирована версия 1, алиас challenger
$ python -m src.registry promote
registry   champion не был задан: версия 1 становится champion
# кандидат Optuna
registry   зарегистрирована версия 2, алиас challenger
registry   roc_auc: challenger v2 = 0.7780, champion v1 = 0.7800 -> оставляем прежнего
# заведомо слабый кандидат: LogisticRegression C = 0.01
registry   зарегистрирована версия 3, алиас challenger
registry   roc_auc: challenger v3 = 0.7519, champion v1 = 0.7800 -> оставляем прежнего
```

| Алиас | Версия | Модель | Параметры | ROC AUC (тест) | run_id |
|---|---|---|---|---|---|
| **champion** | 1 | RandomForest | 300 / 10 / 20 | **0.7800** | `c098039a` |
| — | 2 | HistGradientBoosting (Optuna) | 400 / 3 / 98, lr 0.0184 | 0.7780 | `1f050c9f` |
| challenger | 3 | LogisticRegression | C = 0.01 | 0.7519 | `4e9c0ab8` |

![Реестр моделей: алиасы champion и challenger](reports/figures/mlflow_registry.png)

### Модель из реестра по алиасу

```python
import mlflow, pandas as pd

model = mlflow.sklearn.load_model("models:/credit-default-classifier@champion")
sample = pd.read_csv("data/features/test.csv").drop(columns=["default"]).head(5)
model.predict_proba(sample)[:, 1].round(3)
# array([0.32 , 0.044, 0.323, 0.111, 0.163])  — RandomForestClassifier, версия 1
```

Ни пути к файлу, ни параметров обучения не нужно: достаточно имени модели и алиаса.

### autolog и ручное логирование (дополнительное задание)

`python scripts/autolog_compare.py` обучает ту же модель с `mlflow.sklearn.autolog()` и сравнивает
содержимое запусков:

| Что записано | Ручное логирование | autolog |
|---|---|---|
| Параметры (9 / 19) | C, class_weight, learning_rate, max_depth, min_samples_leaf, model, n_estimators, seed, subsample | bootstrap, ccp_alpha, class_weight, criterion, max_depth, max_features, max_leaf_nodes, max_samples, min_impurity_decrease, min_samples_leaf, min_samples_split, min_weight_fraction_leaf, monotonic_cst, n_estimators, n_jobs, oob_score, random_state, verbose, warm_start |
| Метрики (6 / 8) | accuracy, f1, pr_auc, precision, recall, roc_auc | RandomForestClassifier_score_x_test, training_accuracy_score, training_f1_score, training_log_loss, training_precision_score, training_recall_score, training_roc_auc, training_score |
| Теги (2 / 2) | data_md5, git_commit | estimator_class, estimator_name |
| Артефакты запуска (0 / 5) | — | estimator.html, metric_info.json, training_confusion_matrix.png, training_precision_recall_curve.png, training_roc_curve.png |
| Файлы модели (7 / 7) | model/MLmodel, model/conda.yaml, model/input_example.json, model/model.pkl, model/python_env.yaml, model/requirements.txt, model/serving_input_example.json | model/MLmodel, model/conda.yaml, model/input_example.json, model/model.pkl, model/python_env.yaml, model/requirements.txt, model/serving_input_example.json |

autolog записывает все гиперпараметры оценщика, включая значения по умолчанию, но метрики
только **на обучающей выборке** (`training_*`) плюс `score` на тесте. Метрики бизнес-задачи
(ROC AUC и F1 на отложенном тесте), версия данных DVC и коммит Git в нём не появляются, а
модель сохраняется без явного списка зависимостей. Зато он даёт бесплатные графики
(ROC, PR, матрица ошибок). Вывод: autolog удобен для черновых экспериментов, а для
воспроизводимого пайплайна нужно ручное логирование — именно оно связывает запуск
с данными и тестовой метрикой, по которой работает правило продвижения.

Третье дополнительное задание (перебор в отдельном сеансе Colab с общим экспериментом)
требует общего сетевого сервера MLflow. Без DagsHub такого сервера нет, поэтому оно не выполнялось.
