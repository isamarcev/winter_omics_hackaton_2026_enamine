# Cell Painting — репозиторій хакатону

Winter Omics Hackathon, Київ, 19–20 грудня 2026. Челендж Enamine: вплив чотирьох сполук на клітини 4T1 за даними Cell Painting, плюс бонус — механізм дії невідомої сполуки X на MDA-MB-231.

Завдання записане в [docs/challenge.md](docs/challenge.md), методи й обмеження — в [docs/methods.md](docs/methods.md). Дані організаторів у репозиторій не входять (`data/`, `runs/` і `submission/` у `.gitignore`); нижче — як покласти їх на місце й отримати ті самі числа.

## Відтворення результатів

Чотири кроки: оточення → дані → запуск → звірка. Кожен запуск детермінований (`seed` у конфігу): повторний прогін на тих самих файлах дає ті самі `metrics.json`.

### 1. Оточення

Потрібні Python 3.12 і [uv](https://docs.astral.sh/uv/); версії всіх бібліотек зафіксовано в `uv.lock`. `make` зручний, але не обов'язковий: до кожної команди нижче є прямий відповідник.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh   # якщо uv ще немає; Windows — див. сайт uv
git clone <адреса репозиторію> && cd winter_omics_hackaton
uv sync --locked                                  # те саме, що make setup
```

`uv sync` сам поставить Python 3.12, якщо його немає в системі. Перевірено на macOS (arm64) і Linux.

### 2. Дані

Файли організаторів покласти під такими іменами (шляхи записані в `configs/enamine*.yaml`; іншу назву можна передати через `--input`):

| Файл | Куди | SHA-256 (початок) |
|---|---|---|
| основний набір, 4T1 | `data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv` | `9d05872df2ca` |
| бонус, MDA-MB-231 | `data/bonus-task/CP_MDA_MB_231_summary_by_well_bonus_task.csv` | `4642520fe5a4` |

Карти планшетів організаторів (`.xlsx`) не потрібні: розкладка закодована в `src/cellpainting/data/enamine.py` за таблицею завдання, і крок 3 сам записує її в `data/raw/plate_map_*.csv`.

Для бонусу ще потрібен публічний референс LINCS Cell Painting (69 МБ, [broadinstitute/lincs-cell-painting](https://github.com/broadinstitute/lincs-cell-painting), ревізія `0618701`):

```sh
make lincs
```

або те саме без `make`:

```sh
mkdir -p data/external/lincs && cd data/external/lincs
REPO=broadinstitute/lincs-cell-painting/061870127481dcd73c29df85ebcfddeac2ed0828
curl -fLO https://media.githubusercontent.com/media/$REPO/consensus/2016_04_01_a549_48hr_batch1/2016_04_01_a549_48hr_batch1_consensus_modz_dmso.csv.gz
curl -fLO https://raw.githubusercontent.com/$REPO/metadata/moa/repurposing_info_external_moa_map_resolved.tsv
cd ../../..
```

Контрольні суми: `23037a531067…` (профілі) і `fa06cb8310a5…` (назви сполук). Перевірити всі файли разом: `shasum -a 256 data/main-task/*.csv data/bonus-task/*.csv data/external/lincs/*`.

### 3. Запуск

```sh
make reproduce
```

або те саме прямими командами, у цьому порядку (бонус читає таблицю напрямків, яку лишає референс, тому референс іде перед ним):

```sh
uv run cellpainting platemap --config configs/enamine.yaml       --plate main    # розкладка 4T1
uv run cellpainting platemap --config configs/enamine_bonus.yaml --plate bonus   # розкладка MDA-MB-231
uv run cellpainting run --config configs/enamine.yaml            # warm-up: 6 кроків, 13 умов
uv run cellpainting run --config configs/lincs.yaml              # референс LINCS для бонусу
uv run cellpainting run --config configs/enamine_compare.yaml    # основне завдання
uv run cellpainting run --config configs/enamine_bonus.yaml      # бонус: сполука X
```

Разом близько хвилини. Кожна команда друкує теку свого запуску.

### 4. Що має вийти

Результати лежать у `runs/<дані>/<задача>/latest/`: `report.html` (одна сторінка з рисунками), `tables/` (CSV), `figures/` (PNG), `meta/metrics.json` (числа нижче), `meta/config.json` і `meta/provenance.json` (з якими параметрами, на яких файлах і з якими версіями пакетів).

Самі числа тут не наводяться: результати отримано на даних організаторів, а репозиторій публічний. Звіряти з README затвердженого знімка подачі (`submission/README.md`, збирається кроком 5 і передається разом із подачею): там головні показники кожного запуску з ключами в `meta/metrics.json`. Збіг `meta/metrics.json` зі знімком і є ознакою, що результат відтворено.

Таблиці й числа відтворюються точно. Координати t-SNE й UMAP залежать від платформи і версій бібліотек, тому ці два рисунки на іншій машині можуть виглядати інакше; у висновках вони не використовуються.

Таблиця warm-up, яку просять організатори (13 умов): `runs/enamine-4t1/warmup/latest/tables/warmup_metrics.csv`. Профілі умов: `condition_profiles.csv` там само і `profiles-pooled.csv` в основному завданні.

### 5. Знімок для подачі

```sh
make submission BY="ім'я"
# або: uv run cellpainting submission --by "ім'я"
```

Збирає теку `submission/` — копію таблиць, рисунків і метаданих чотирьох запусків із `MANIFEST.json` (sha256 кожного файлу) і власним README. Докладніше — нижче, у розділі «Подача».

### Перевірка коду

```sh
make lint && make test
# або: uv run ruff check . && uv run pytest -q
```

Тести не потребують даних організаторів: вони працюють на фікстурі тієї самої форми.

## Без даних організаторів: фікстура

Синтетичний набір тієї самої форми (52 лунки × 238 ознак з назвами IN Carta) генерується сам; числа на ньому кажуть лише, що код працює.

| make | пряма команда | що робить |
|---|---|---|
| `make setup` | `uv sync --locked` | оточення і залежності |
| `make fixtures` | `uv run cellpainting generate --config configs/warmup.yaml` і те саме з `configs/bonus.yaml` | згенерувати фікстури |
| `make warmup` | `uv run cellpainting run --config configs/warmup.yaml` | warm-up |
| `make compare` | `uv run cellpainting run --config configs/compare.yaml` | основне завдання |
| `make bonus` | `uv run cellpainting run --config configs/bonus.yaml` | бонус |
| `make reference` | `uv run cellpainting run --config configs/lincs.yaml` | референс LINCS |
| `make test`, `make lint` | `uv run pytest -q`, `uv run ruff check .` | тести і стиль |

Перелік усіх цілей: `make help`.

## Три завдання — три воркфлоу

| Завдання | Конфіг на справжніх даних | Що лишає по собі |
|---|---|---|
| **Warm-up** (залік/незалік) | `configs/enamine.yaml` | `warmup_metrics.csv`, `condition_profiles.csv`, `normalized_wells.csv`, `feature_selection.csv` |
| **Основне** (порівняння 4 сполук) | `configs/enamine_compare.yaml` | сила ефекту на двох шкалах із порогом шуму, доза-відповідь, подібність із кластеризацією, розрізнення сполук на рівні лунок, що змінюється, спільна вісь і власний залишок сполук, чутливість до щільності, ефект колонки планшета, карти лунок PCA / t-SNE / UMAP |
| **Бонус** (механізм дії X) | `configs/enamine_bonus.yaml` | матриця доказів і ранжування п'яти класів, похідні величини (сумарна ДНК тощо), звірка напрямків із LINCS |
| Референс для бонусу | `configs/lincs.yaml` | напрямки змін по класах A–E з LINCS і звірка з `configs/moa_classes.yaml` ([docs/resources.md](docs/resources.md)) |

Warm-up реалізований **суворо за інструкцією організаторів** і не змінюється: це умова допуску. Усе, що ми вважаємо кращим — сила ефекту на розкиді, об'єднаному по реплікатах, зі своїм порогом шуму, збалансована по каналах сила ефекту, стійка медіана |z|, аналіз без залежних від щільності ознак — живе в основному завданні, пишеться в окремі колонки й файли поруч з офіційними числами і обґрунтоване в [docs/methods.md](docs/methods.md).

## Що закодовано один раз і більше ніде

- **Розкладка планшета** — `src/cellpainting/data/enamine.py`. Рядок K порожній, EC20 для Cmpd 2 — у рядку O. Це головна пастка автоматичного парсингу, і вона покрита тестом.
- **Назва ознаки** — `src/cellpainting/features.py`: `Nuclei Count wv1` → об'єкт `Nuclei`, вимірювання `count`, канал `wv1`, структура `DNA`. Звідси групування по каналах і типах вимірювання.
- **Відкриті питання до організаторів** (ddof, область кореляції, яку ознаку з пари лишати) — поля конфіга, а не константи в коді. Відповідь = один рядок YAML.

## Інший файл тієї самої форми

Якщо файл організаторів має іншу назву або формат, спершу подивитися, як він читається:

```sh
uv run cellpainting inspect --config configs/enamine.yaml --input <шлях до файлу>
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
uv run cellpainting predict    --config configs/classification.yaml --model runs/synthetic/classification/latest/meta/model.joblib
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

`runs/index.html` — таблиця всіх запусків, згрупована по даних і по задачах, з посиланнями на окремі звіти й на останній звіт кожної задачі. Перебудовується автоматично після кожного запуску або вручну:

```sh
make report
```

Оформлення команди живе в `src/cellpainting/reporting/branding.py`: назва, подія і п'ять кольорів каналів Cell Painting. Знак малюється з цієї ж палітри, тому зміна кольорів міняє і логотип, і акценти у звітах.

Фігури бувають двох видів. Загальні (QC, PCA) малюються для будь-якого запуску в `reporting/plots.py`. Фігури конкретного завдання — heatmap профілів по каналах, сила ефекту по каналах і крива доза-відповідь — будує воркфлоу через `reporting/figures.py` і віддає їх у `WorkflowResult.figures`; звіт просто вбудовує те, що отримав.

Звіт не знає нічого про конкретну задачу: метрики рендеряться з тієї форми, яку повернув воркфлоу — число, словник, матриця. Метрика, зареєстрована після брифінгу, з'явиться у звіті сама, без правок у `reporting/`.

## Дашборд для команди (`make share`)

Сторінка поверх `runs/` для тих, хто не відкриває термінал: три напрями (warm-up, основне завдання, бонус) → запуски → звіти, таблиці, фігури. Біля заголовків, таблиць, рисунків і карток є кнопка 💬 — питання, зауваження, уточнення або відповідь прямо на елементі; на сторінці «Завдання» — чек-лист по людях зі статусами.

**Сторінка лише для перегляду і захищена паролем, бо показує результати на даних організаторів.** Сервер нічого не запускає за запитом (ні пайплайн, ні тести), слухає тільки `127.0.0.1`, нічого нікуди не вивантажує; тунель лише пересилає запити на цей комп'ютер, поки працює `make share`. Посилання й пароль — тільки для команди.

```bash
make serve     # локально: http://127.0.0.1:8787
make share     # те саме + тунель ngrok із постійною адресою
make checks    # один раз прогнати lint і тести; статус з'явиться на головній
make comments  # відкриті коментарі в терміналі (ARGS=--all — разом із вирішеними)
make tasks     # завдання з поточними статусами
```

- **Пароль.** Вводиться один раз на браузер (cookie на 30 днів), ім'я для коментарів запам'ятовується в браузері. Пароль друкується в терміналі при старті сервера. Якщо `SHARE_PASSWORD` не задано, він генерується один раз і лежить у `runs/_share/secret.json` (разом із ключем підпису cookie; `runs/` не комітиться). Зміна пароля скидає всі входи.
- **Постійна адреса.** Скопіювати `.env.share.example` у `.env.share` (не комітиться) і вписати `NGROK_DOMAIN` — домен, зарезервований у кабінеті ngrok (Domains). Без нього адреса випадкова і змінюється після перезапуску. Там само за бажанням `SHARE_PASSWORD` і `SHARE_PORT`. Потрібен встановлений і налаштований `ngrok` (`brew install ngrok`, `ngrok config add-authtoken <токен>`).
- **Коментарі** дописуються в `runs/_share/comments.jsonl` — по одній події на рядок (`create` / `resolve` / `reopen`), файл ніколи не переписується. Поточний стан — згортка подій: `make comments` у терміналі, сторінка «Всі коментарі» в браузері, або `cellpainting.share.comments.read_comments("runs")` з Python. Коментар прив'язаний до сторінки й до тексту заголовка / імені рисунка, а не до конкретного запуску, тому переживає перезапуск пайплайна.
- **Редагування.** Біля кожного коментаря й відповіді є «редагувати» (для чужих — менш помітна «⋯» із підтвердженням): змінюються текст і тип, автор і прив'язка лишаються. Облікових записів немає, тому редагувати може будь-хто з паролем, але правка дописується окремою подією `edit` з іменем того, хто правив; попередні версії нікуди не зникають — їх видно під «історія змін» і в `make comments`.
- **Мітки.** Кнопка «📍 Поставити мітку» (внизу праворуч) вмикає режим, у якому клік або тап по будь-якому місцю сторінки ставить пронумеровану мітку з коментарем саме там; Esc або та сама кнопка вимикає режим. Мітка зберігається в тому ж `comments.jsonl` як поле `pin` події `create`: частки (0–1) від розміру елемента, до якого вона прив'язана — рисунка, рядка таблиці (за текстом першої клітинки), картки або розділу під найближчим заголовком, — тому не з'їжджає на телефоні й після змін вище по сторінці. Якщо рисунок із того часу перегенеровано, мітка лишається на місці з позначкою «поставлено на попередній версії»; якщо рядка чи елемента вже немає — тред видно в панелі «Коментарі сторінки» з приміткою.
- **Завдання** власник пише руками в `runs/_share/tasks.json` (сервер перечитує файл на кожен запит); статуси й галочки кроків із браузера дописуються в `runs/_share/tasks.jsonl` так само, як коментарі. Формат файлу — у `docs/runbook.md`, розділ 6.
- **Новий напрям чи задача** — один рядок у `DIRECTIONS` (`src/cellpainting/share/discovery.py`); задачі поза списком показуються під «Інше».

## Подача: затверджений знімок (`make submission`)

`make submission` (або `make submission BY="ім'я"`) збирає теку `submission/` — **копію** таблиць (CSV), рисунків (PNG), `metrics.json`, `config.json` і `provenance.json` з поточних `latest`-запусків на справжніх даних: `warmup/`, `main/`, `bonus/` і `bonus/reference/`. Поруч лягають `warmup_conditions.csv` (таблиця 13 умов, яку просять організатори), `MANIFEST.json` (коли, хто, з якого коміту і яких запусків, sha256 кожного файлу і вхідних даних) та `README.md`, згенерований із реальних чисел знімка. Наступні запуски пайплайна знімок не змінюють; повторна команда замінює його цілком, а якщо якогось запуску бракує — нічого не чіпає і каже, що запустити. Звідки брати кожну частину, описано в одному місці — `PARTS` у `src/cellpainting/submission/snapshot.py`; інше джерело — `uv run cellpainting submission --source main=<source>`.

**`submission/` містить результати на даних організаторів, а репозиторій публічний, тому тека в `.gitignore`.** Чи публікувати її — окреме рішення.

На дашборді це розділ «Затверджений варіант» (`/approved`, файли — під `/submission/`, так само під паролем): коли й ким затверджено, з яких запусків, посилання на README, таблицю warm-up і файли кожного завдання. Якщо після затвердження з'явився новіший запуск, блок на головній, картка і сторінка напряму показують «є новіший запуск, не затверджений». Затвердити з браузера не можна — тільки `make submission` у терміналі.

## Що лежить у `runs/`

Спершу — на яких даних (`source` із конфіга), потім — яка задача, потім — коли. Запуски на синтетичній фікстурі й на справжніх плашках ніколи не лежать поруч.

```
runs/
  index.html                  # усі запуски: дані → задача → найновіші зверху
  enamine-4t1/                # source із конфіга
    compare/                  # задача
      latest -> 20261219-…    # символьне посилання на останній завершений запуск
      20261219-120000/
        report.html           # почати звідси: одна сторінка, фігури вбудовані
        report.md             # те саме для термінала, з посиланнями на файли
        tables/               # усі таблиці результатів, CSV
        figures/              # усі фігури, PNG
        meta/                 # конфіг, QC, provenance, метрики, збережена передобробка
```

Тека запуску названа часом `YYYYMMDD-HHMMSS`, тому `ls` усередині задачі читається як історія; другий запуск у ту саму секунду отримує суфікс `-2`. `latest` оновлюється лише коли запуск дійшов до кінця, тож шлях на кшталт `runs/enamine-4t1/compare/latest/tables/dose-response.csv` завжди веде до готового результату. Теки, що починаються з `_` (наприклад `runs/_archive/` зі старими запусками), в індекс не потрапляють.

Починай з `report.html` (або `report.md`, якщо ти в терміналі). Далі: `tables/` — таблиці задачі й `feature-stats.csv` (якість даних до будь-якого навчання); `figures/` — ті самі фігури, що у звіті, окремими файлами (у назвах дефіси замість пробілів: `dose-response.png`); `meta/metrics.json` — числа; `meta/qc.json` — якість даних; `meta/selection.json` — які ознаки вижили і чому решта ні; `meta/config.json` — повна резолвлена конфігурація з усіма дефолтами; `meta/provenance.json` — хеш входу, версії пакетів, час; `meta/processed.parquet` і `meta/preprocessor.joblib` — нормалізовані профілі та збережена передобробка. Класифікація додає `tables/splits.csv`, `tables/predictions.csv`, `meta/split-verification.json` і `meta/model.joblib`; пошук реплік — `meta/*-neighbors.parquet`.

Порівнювати метрики двох запусків можна лише після звірки `meta/provenance.json` (той самий вхід) і `meta/config.json` (та сама передобробка).

## Ролі в команді

| Хто | За що відповідає | Де це в репозиторії |
|---|---|---|
| Інженер | схема, мапінг колонок, plate map, warm-up, відтворюваність | `data/`, `profiling/`, `workflows/warmup.py` |
| Data scientist | метрики відмінності, подібність, доза-відповідь, валідація | `analysis/`, `workflows/compare.py` |
| Біолог №1 | словник ознак, інтерпретація змін, піперин | `top-features.csv`, `group-effects.csv`, `docs/methods.md` |
| Біолог №2 | п'ять класів механізму дії, джерела, матриця доказів | `configs/moa_classes.yaml` |

Матрицю доказів і очікування по класах пишуть біологи — код лише рахує те, що там записано. Відкриті питання до організаторів зібрані в кінці [docs/challenge.md](docs/challenge.md): кожна відповідь міняє один рядок YAML, а не код.

[Завдання](docs/challenge.md) · [Runbook](docs/runbook.md) · [Архітектура](docs/architecture.md) · [Контракт даних](docs/data_contract.md) · [Методи й обмеження](docs/methods.md) · [Перевірка](docs/experiments.md)
