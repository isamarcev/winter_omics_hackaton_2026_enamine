# Cell Painting — репозиторій хакатону

Winter Omics Hackathon, Київ, 19–20 грудня 2026. Челендж Enamine: вплив чотирьох сполук на клітини 4T1 за даними Cell Painting, плюс бонус — механізм дії невідомої сполуки X на MDA-MB-231.

**Підсумок: 2 місце.** Хакатон завершено, репозиторій лишається як архів. Що ми робили, в якій послідовності, які гіпотези перевіряли і що з них вийшло — у [docs/journey.md](docs/journey.md).

Завдання записане в [docs/challenge.md](docs/challenge.md), методи й обмеження — в [docs/methods.md](docs/methods.md). Дані організаторів і результати на них у репозиторій не входять (`data/`, `runs/` і `submission/` у `.gitignore`); нижче — як покласти дані на місце й отримати ті самі числа.

## Швидкий старт

Потрібні macOS або Linux (на Windows — WSL), `git`, `curl`, `make` і [uv](https://docs.astral.sh/uv/). Python 3.12 `uv` ставить сам; версії всіх бібліотек зафіксовано в `uv.lock`, інших залежностей немає.

**1. Код і оточення**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh   # якщо uv ще немає
git clone https://github.com/isamarcev/winter_omics_hackaton_2026_enamine.git
cd winter_omics_hackaton_2026_enamine
make setup          # оточення і публічний референс LINCS для бонусу
```

**2. Дані організаторів.** Створити дві теки й покласти в них файли рівно під цими іменами:

```sh
mkdir -p data/main-task data/bonus-task
```

| Файл | Куди | SHA-256 (початок) |
|---|---|---|
| основний набір, 4T1 | `data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv` | `9d05872df2ca` |
| бонус, MDA-MB-231 | `data/bonus-task/CP_MDA_MB_231_summary_by_well_bonus_task.csv` | `4642520fe5a4` |

**3. Публічний референс для бонусу.** `make setup` уже завантажив його в `data/external/lincs/`: це LINCS Cell Painting, 69 МБ ([broadinstitute/lincs-cell-painting](https://github.com/broadinstitute/lincs-cell-painting), ревізія `0618701`). Він потрібен лише бонусу: warm-up і основне завдання рахуються без нього. Якщо мережі під час встановлення не було, `make lincs` завантажить його окремо, а `make reproduce` зробить це сам перед запуском. Перевірити всі вхідні файли (суми LINCS — `23037a531067…` для профілів і `fa06cb8310a5…` для назв сполук):

```sh
shasum -a 256 data/main-task/*.csv data/bonus-task/*.csv data/external/lincs/*
```

**4. Запуск** — карти планшетів, warm-up, референс LINCS, основне завдання, бонус. Перший раз близько півтори хвилини, повторно — близько 35 секунд:

```sh
make reproduce
```

**5. Звірка.** Тека `submission/` — затверджений знімок результатів, який передавався разом із подачею (у репозиторії його немає); якщо він у вас є, покласти його в корінь репозиторію. Якщо всі чотири команди нічого не друкують, результат відтворено:

```sh
diff runs/enamine-4t1/warmup/latest/meta/metrics.json submission/warmup/metrics.json
diff runs/enamine-4t1/compare/latest/meta/metrics.json submission/main/metrics.json
diff runs/enamine-mdamb231/moa/latest/meta/metrics.json submission/bonus/metrics.json
diff runs/lincs-cpg0004-a549/moa_reference/latest/meta/metrics.json submission/bonus/reference/metrics.json
```

**6. За бажанням.** `make research` — окремі дослідження, на які посилаються слайди (код у `research/`, результати в `runs/research/`, близько шести хвилин). `make lint && make test` — перевірка коду, близько 70 секунд; даних організаторів тести не потребують. `make submission BY="ім'я"` — зібрати знімок `submission/` заново.

### Без `make`

`make` лише скорочує команди; усе те саме можна зробити напряму. Кроки 1, 3 і 4:

```sh
uv sync --locked                                                 # оточення
mkdir -p data/external/lincs && cd data/external/lincs           # референс LINCS (лише для бонусу)
REPO=broadinstitute/lincs-cell-painting/061870127481dcd73c29df85ebcfddeac2ed0828
curl -fLO https://media.githubusercontent.com/media/$REPO/consensus/2016_04_01_a549_48hr_batch1/2016_04_01_a549_48hr_batch1_consensus_modz_dmso.csv.gz
curl -fLO https://raw.githubusercontent.com/$REPO/metadata/moa/repurposing_info_external_moa_map_resolved.tsv
cd ../../..
uv run cellpainting platemap --config configs/enamine.yaml       --plate main    # розкладка 4T1
uv run cellpainting platemap --config configs/enamine_bonus.yaml --plate bonus   # розкладка MDA-MB-231
uv run cellpainting run --config configs/enamine.yaml            # warm-up
uv run cellpainting run --config configs/lincs.yaml              # референс LINCS: перед бонусом
uv run cellpainting run --config configs/enamine_compare.yaml    # основне завдання
uv run cellpainting run --config configs/enamine_bonus.yaml      # бонус: сполука X
```

Крок 6:

```sh
mkdir -p runs/research                                           # окремі дослідження
for study in build effect_measure_choice piperine_vs_cmpd1 common_response structures \
    mentor_dose_by_dose visualization_choice bonus_validation report_checks \
    mentor_bonus_nucleus separability_checks cmpd3_nucleus; do
  uv run python -m research.$study || break
done
uv run ruff check . && uv run pytest -q                          # перевірка коду
uv run cellpainting submission --by "ім'я"                       # зібрати знімок заново
```

## Стан після хакатону

Робочу теку почищено: даних організаторів, референсу LINCS, запусків (`runs/`) і знімка подачі (`submission/`) більше немає, оточення теж. Підсумки з головними числами й рисунками — у [docs/journey.md](docs/journey.md). Код працює на синтетичній фікстурі одразу після `make setup` (`make warmup`, `make compare`, `make bonus`); кроки нижче відтворюють справжні результати, якщо є файли організаторів.

## Де результати

`runs/<дані>/<задача>/latest/`: `report.html` (одна сторінка з рисунками), `tables/` (CSV), `figures/` (PNG), `meta/metrics.json` (числа), `meta/config.json` і `meta/provenance.json` (параметри, вхідні файли, версії пакетів). Таблиця warm-up, яку просять організатори, — `runs/enamine-4t1/warmup/latest/tables/warmup_metrics.csv`. Усі числа з путівником по файлах — у `submission/README.md`; головні з них, разом із ходом міркувань, — у [docs/journey.md](docs/journey.md).

## Межі відтворюваності

Запуски детерміновані (`seed` у конфігу): таблиці, метрики й рисунки на тих самих файлах збігаються. Виняток — координати t-SNE й UMAP: вони залежать від платформи й версій бібліотек, тому ці два рисунки на іншій машині можуть виглядати інакше; у висновках вони не використовуються. Перевірено на macOS (arm64) і Linux.

## Документація

- [docs/journey.md](docs/journey.md) — підсумок після хакатону: хронологія, гіпотези, висновки, уроки
- [docs/usage.md](docs/usage.md) — подробиці відтворення, фікстура без даних організаторів, інші файли й джерела даних, окремі команди, виклик із Python
- [docs/runbook.md](docs/runbook.md) — порядок дій від файлу до подачі, знімок `submission/`, що лежить у `runs/`, візуальний звіт, ролі
- [docs/dashboard.md](docs/dashboard.md) — дашборд для команди: пароль, тунель, коментарі, завдання
- [docs/challenge.md](docs/challenge.md) · [docs/methods.md](docs/methods.md) · [docs/architecture.md](docs/architecture.md) · [docs/data_contract.md](docs/data_contract.md) · [docs/experiments.md](docs/experiments.md) · [docs/resources.md](docs/resources.md)
