# Використання: подробиці

Усе, що не вмістилося в короткий [README](../README.md): подробиці відтворення, фікстура, інші файли й джерела даних, окремі команди, виклик із Python.

## Відтворення на даних організаторів: подробиці

Кожен запуск детермінований (`seed` у конфігу): повторний прогін на тих самих файлах дає ті самі `metrics.json`. Шляхи до файлів організаторів записані в `configs/enamine*.yaml`; іншу назву можна передати через `--input`.

Карти планшетів організаторів (`.xlsx`) не потрібні: розкладка закодована в `src/cellpainting/data/enamine.py` за таблицею завдання, і крок 3 сам записує її в `data/raw/plate_map_*.csv`.

Порядок команд у `make reproduce` не довільний: бонус читає таблицю напрямків, яку лишає референс LINCS, тому референс іде перед ним. Кожна команда друкує теку свого запуску.

Результати лежать у `runs/<дані>/<задача>/latest/`: `report.html` (одна сторінка з рисунками), `tables/` (CSV), `figures/` (PNG), `meta/metrics.json` (числа нижче), `meta/config.json` і `meta/provenance.json` (з якими параметрами, на яких файлах і з якими версіями пакетів).

Самі числа тут не наводяться: результати отримано на даних організаторів, а репозиторій публічний. Звіряти з README затвердженого знімка подачі (`submission/README.md`, збирається `make submission` і передається разом із подачею): там головні показники кожного запуску з ключами в `meta/metrics.json`. Збіг `meta/metrics.json` зі знімком і є ознакою, що результат відтворено.

Таблиця warm-up, яку просять організатори (13 умов): `runs/enamine-4t1/warmup/latest/tables/warmup_metrics.csv`. Профілі умов: `condition_profiles.csv` там само і `profiles-pooled.csv` в основному завданні.

Тести не потребують даних організаторів: вони працюють на фікстурі тієї самої форми.

## Окремі дослідження (`make research`)

Тринадцять одноразових досліджень, на числа яких посилаються слайди чи які просили біологи, лежать у теці `research/`: по модулю на дослідження, спільне — в `research/common.py`. Вони читають `latest`-запуски основного завдання, бонусу й референсу та файли з `data/`, тому запускаються після `make reproduce`; таблиці (CSV), рисунки (PNG) і сторінки (HTML) пишуть у `runs/research/`.

```sh
make research                               # усі тринадцять, близько шести хвилин
uv run python -m research.common_response   # одне дослідження
```

Висновки сторінок сформульовано на даних організаторів, а репозиторій публічний, тому в коді їх немає: дослідження читає їх із `runs/research/notes/<сторінка>.txt` (розділи `[[ключ]]`, у тексті можна посилатися на пораховані величини як `{threshold:.2f}`). Без цього файлу сторінка збирається з таблицями, рисунками, описом методу і позначкою на місці висновків; таблиці й рисунки від нього не залежать. Готові сторінки з висновками входять у знімок подачі (`submission/research/`).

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
| Референс для бонусу | `configs/lincs.yaml` | напрямки змін по класах A–E з LINCS і звірка з `configs/moa_classes.yaml` ([resources.md](resources.md)) |

Warm-up реалізований **суворо за інструкцією організаторів** і не змінюється: це умова допуску. Усе, що ми вважаємо кращим — сила ефекту на розкиді, об'єднаному по реплікатах, зі своїм порогом шуму, збалансована по каналах сила ефекту, стійка медіана |z|, аналіз без залежних від щільності ознак — живе в основному завданні, пишеться в окремі колонки й файли поруч з офіційними числами і обґрунтоване в [methods.md](methods.md).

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

Покроково, з перевірками на кожному етапі — [runbook.md](runbook.md).

## Інші джерела даних (LINCS, JUMP)

```sh
cp configs/external.example.yaml configs/lincs.yaml   # вкажи свій шлях до файлу
uv run cellpainting inspect --config configs/lincs.yaml
```

`input` приймає один файл, список файлів або маску `data/external/*.parquet` — плашки склеюються, якщо набір колонок збігається. Якщо в даних немає єдиного ключа лунки, збери його через `schema.sample_id_from: [plate_id, well_id]`; зайві числові блоки на кшталт `Image_*` прибираються через `schema.drop_prefixes`. Перевірений на справжніх плашках JUMP шаблон — `configs/jump.example.yaml`.

`inspect` друкує два блоки: `unmapped` — що в таблиці схоже на ознаки, що на ідентифікатори і яких канонічних колонок бракує; `mapped` — QC, якщо схема вже сходиться. Це перше, що варто запустити на даних організаторів. Контракт колонок — [data_contract.md](data_contract.md).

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
