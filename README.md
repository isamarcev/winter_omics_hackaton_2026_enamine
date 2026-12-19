# Cell Painting — репозиторій хакатону

Winter Omics Hackathon, Київ, 19–20 грудня 2026. Челендж Enamine: вплив чотирьох сполук на клітини 4T1 за даними Cell Painting, плюс бонус — механізм дії невідомої сполуки X на MDA-MB-231.

Завдання відоме й записане в [docs/challenge.md](docs/challenge.md). Даних організаторів ще немає, тому все працює на фікстурі тієї самої форми: 52 лунки × 238 ознак з назвами IN Carta. У п'ятницю міняється один рядок — `input` у конфігу.

## Швидкий старт

```sh
make setup       # uv sync — оточення і залежності
make warmup      # офіційні 6 кроків → таблиця з 13 умов
make compare     # основне завдання: 5 питань → 10 таблиць
make bonus       # ранжування класів механізму дії сполуки X
make test        # повний набір тестів
make lint
```

Далі — `runs/index.html`: таблиця всіх запусків із посиланнями на звіти. Числа на фікстурі синтетичні: вони кажуть, що код працює, і нічого не кажуть про біологію.

## Три завдання — три воркфлоу

| Завдання | Команда | Що лишає по собі |
|---|---|---|
| **Warm-up** (залік/незалік) | `make warmup` | `warmup_metrics.csv`, `condition_profiles.csv`, `normalized_wells.csv`, `feature_selection.csv` |
| **Основне** (порівняння 4 сполук) | `make compare` | сила ефекту проти контрольного нуля, доза-відповідь, подібність із кластеризацією, розрізнення сполук на рівні лунок, що змінюється, чутливість до щільності, ефект колонки планшета, карти лунок PCA / t-SNE / UMAP |
| **Бонус** (механізм дії X) | `make bonus` | матриця доказів і ранжування п'яти класів |
| Референс для бонусу | `make reference` | напрямки змін по класах A–E з LINCS і звірка з `configs/moa_classes.yaml` (потрібні файли з [docs/resources.md](docs/resources.md)) |

Warm-up реалізований **суворо за інструкцією організаторів** і не змінюється: це умова допуску. Усе, що ми вважаємо кращим — збалансована по каналах сила ефекту, стійка медіана |z|, аналіз без залежних від щільності ознак — живе в `compare` і підписане як відхилення з обґрунтуванням.

## Що закодовано один раз і більше ніде

- **Розкладка планшета** — `src/cellpainting/data/enamine.py`. Рядок K порожній, EC20 для Cmpd 2 — у рядку O. Це головна пастка автоматичного парсингу, і вона покрита тестом.
- **Назва ознаки** — `src/cellpainting/features.py`: `Nuclei Count wv1` → об'єкт `Nuclei`, вимірювання `count`, канал `wv1`, структура `DNA`. Звідси групування по каналах і типах вимірювання.
- **Відкриті питання до організаторів** (ddof, область кореляції, яку ознаку з пари лишати) — поля конфіга, а не константи в коді. Відповідь = один рядок YAML.

## Коли приїдуть справжні дані

```sh
cp configs/enamine.example.yaml configs/enamine.yaml   # вписати шлях до файлу
uv run cellpainting inspect --config configs/enamine.yaml
uv run cellpainting run     --config configs/enamine.yaml
```

Читаються CSV / TSV / TXT (роздільник `,`, `;` чи таб і десяткова кома визначаються самі), `.xlsx` (перший аркуш) і Parquet. Лунка приводиться до `C02` з будь-якого запису — `C2`, `C02`, `C - 2`, або з окремих колонок рядка й стовпця.

Якщо в таблиці немає сполуки й дози — розкладка підключається як plate map:

```sh
uv run cellpainting platemap --config configs/enamine.yaml --plate main
```

Покроково, з перевірками на кожному етапі — [docs/runbook.md](docs/runbook.md).

## Інші джерела даних (LINCS, JUMP)

```sh
cp configs/external.example.yaml configs/lincs.yaml   # вкажи свій шлях до файлу
uv run cellpainting inspect --config configs/lincs.yaml
```

`input` приймає один файл, список файлів або маску `data/external/*.parquet` — плашки склеюються, якщо набір колонок збігається. Якщо в даних немає єдиного ключа лунки, збери його через `schema.sample_id_from: [plate_id, well_id]`; зайві числові блоки на кшталт `Image_*` прибираються через `schema.drop_prefixes`. Перевірений на справжніх плашках JUMP шаблон — `configs/jump.example.yaml`.

`inspect` друкує два блоки: `unmapped` — що в таблиці схоже на ознаки, що на ідентифікатори і яких канонічних колонок бракує; `mapped` — QC, якщо схема вже сходиться. Це перше, що варто запустити на даних організаторів. Контракт колонок — [docs/data_contract.md](docs/data_contract.md).

## Окремі команди

```sh
uv run cellpainting run        --config configs/warmup.yaml
uv run cellpainting platemap   --config configs/enamine.yaml --plate main
uv run cellpainting preprocess --config configs/retrieval.yaml
uv run cellpainting retrieve   --config configs/retrieval.yaml
uv run cellpainting train      --config configs/classification.yaml
uv run cellpainting predict    --config configs/classification.yaml --model runs/<ЗАПУСК>/model.joblib
uv run cellpainting run        --config configs/retrieval.yaml --verbose
```

`--input` перекриває шлях із конфіга. Завантажуй через `--model` тільки ті файли, які зробила ваша ж команда: joblib виконує код при розпакуванні.

## З Python

```python
from cellpainting.config import Config
from cellpainting.data.mapping import load_profiles
from cellpainting.evaluation.retrieval import retrieve
from cellpainting.preprocessing.pipeline import Preprocessor, reference_rows, treatment_rows

config = Config.from_yaml("configs/retrieval.yaml")
table = load_profiles(config.input, config.schema)

preprocessor = Preprocessor(config.preprocessing).fit(reference_rows(table, config.preprocessing))
treated = treatment_rows(table, config.preprocessing)
result = retrieve(
    preprocessor.apply(treated), treated.frame, config.retrieval, policy="cross_batch"
)
result.metrics
```

## Візуальний звіт

Кожен запуск лишає `report.html` — самодостатній файл, який відкривається подвійним кліком: фігури вбудовані всередину, тож його можна переслати колезі, і нічого не зламається. Усередині — метрики, якість даних, що відсіяла передобробка, усі фігури й повний конфіг.

`runs/index.html` — таблиця всіх запусків, згрупована по задачах, з посиланнями на окремі звіти. Перебудовується автоматично після кожного запуску або вручну:

```sh
make report
```

Оформлення команди живе в `src/cellpainting/reporting/branding.py`: назва, подія і п'ять кольорів каналів Cell Painting. Знак малюється з цієї ж палітри, тому зміна кольорів міняє і логотип, і акценти у звітах.

Фігури бувають двох видів. Загальні (QC, PCA) малюються для будь-якого запуску в `reporting/plots.py`. Фігури конкретного завдання — heatmap профілів по каналах, сила ефекту по каналах і крива доза-відповідь — будує воркфлоу через `reporting/figures.py` і віддає їх у `WorkflowResult.figures`; звіт просто вбудовує те, що отримав.

Звіт не знає нічого про конкретну задачу: метрики рендеряться з тієї форми, яку повернув воркфлоу — число, словник, матриця. Метрика, зареєстрована після брифінгу, з'явиться у звіті сама, без правок у `reporting/`.

## Що лежить у `runs/`

Кожен запуск — своя тека з іменем `YYYYMMDD-HHMMSS-задача`, тому `ls runs/` читається як історія.

Починай з `report.html` (або `report.md`, якщо ти в терміналі). Далі: `metrics.json` — числа; `qc.json` і `feature-stats.csv` — якість даних до будь-якого навчання; `selection.json` — які ознаки вижили і чому решта ні; `config.json` — повна резолвлена конфігурація з усіма дефолтами; `provenance.json` — хеш входу, версії пакетів, час. Класифікація додає `splits.csv`, `split-verification.json`, `predictions.csv` і `model.joblib`; пошук реплік — `*-neighbors.parquet`.

Порівнювати метрики двох запусків можна лише після звірки `provenance.json` (той самий вхід) і `config.json` (та сама передобробка).

## Ролі в команді

| Хто | За що відповідає | Де це в репозиторії |
|---|---|---|
| Інженер | схема, мапінг колонок, plate map, warm-up, відтворюваність | `data/`, `profiling/`, `workflows/warmup.py` |
| Data scientist | метрики відмінності, подібність, доза-відповідь, валідація | `analysis/`, `workflows/compare.py` |
| Біолог №1 | словник ознак, інтерпретація змін, піперин | `top-features.csv`, `group-effects.csv`, `docs/methods.md` |
| Біолог №2 | п'ять класів механізму дії, джерела, матриця доказів | `configs/moa_classes.yaml` |

Матрицю доказів і очікування по класах пишуть біологи — код лише рахує те, що там записано. Відкриті питання до організаторів зібрані в кінці [docs/challenge.md](docs/challenge.md): кожна відповідь міняє один рядок YAML, а не код.

[Завдання](docs/challenge.md) · [Runbook](docs/runbook.md) · [Архітектура](docs/architecture.md) · [Контракт даних](docs/data_contract.md) · [Методи й обмеження](docs/methods.md) · [Перевірка](docs/experiments.md)
