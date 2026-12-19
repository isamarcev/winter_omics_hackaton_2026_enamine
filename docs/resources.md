# Зовнішні дані

Поки організатори не дали свої дані, це місця, звідки можна взяти справжні профілі Cell Painting для перевірки пайплайна.

- **JUMP Cell Painting** — публічний набір профілів на рівні лунок; є версійований маніфест оброблених профілів і рецепти. [Інструкція із завантаження](https://broadinstitute.github.io/jump_hub/howto/notebooks/11_retrieve_profiles.html)
- **2025_CellPainting_Training (ewald-lab)** — п'ять Parquet-плашок, мапа лунок, інформація про сполуки. Ліцензія репозиторію BSD-3-Clause; умови самого набору даних треба перевірити окремо. [Тека з даними](https://github.com/ewald-lab/2025_CellPainting_Training/tree/main/inputs)

## LINCS Cell Painting (cpg0004) — уже завантажено

Референс для бонусу лежить у `data/external/lincs/` (у git не потрапляє):

| Файл | Що це | SHA-256 (початок) |
|---|---|---|
| `2016_04_01_a549_48hr_batch1_consensus_modz_dmso.csv.gz` (69 МБ) | 10 752 консенсус-профілі × 1781 ознака CellProfiler; A549, 48 год, 1571 сполука × 6 доз, MODZ відносно DMSO, без відбору ознак | `23037a5310677376` |
| `repurposing_info_external_moa_map_resolved.tsv` | сполука → назва, MoA, мішень | `fa06cb8310a5cf80` |

Джерело: [broadinstitute/lincs-cell-painting](https://github.com/broadinstitute/lincs-cell-painting/tree/061870127481dcd73c29df85ebcfddeac2ed0828), ревізія `0618701`, завантажено 2026-12-19. MoA вже є в самих профілях (`Metadata_moa`). Конфіг — `configs/lincs.yaml`.

### Таблиця напрямків по класах

```sh
make reference
```

Пише в `runs/lincs-cpg0004-a549/moa_reference/<час>/tables/` (останній запуск — `…/moa_reference/latest/`):

| Файл | Що в ньому |
|---|---|
| `moa-reference-matrix.csv` | клас × спостереження: напрямок і частка сполук класу, що з ним згодні — таблиця для слайда |
| `moa-reference-directions.csv` | те саме в довгому вигляді: кількість сполук, медіана й квартилі z, частки «вгору» і «вниз» |
| `moa-reference-compounds.csv` | кожна сполука класу з назвою і значеннями — щоб побачити, хто саме стоїть за числом |
| `moa-reference-vs-expectations.csv` | кожне очікування з `configs/moa_classes.yaml` поруч із тим, що показує референс: `agrees`, `conflicts`, `not seen`, `not covered` |

Правила читання живуть у `configs/lincs_reference.yaml`: які сполуки належать класу (регулярний вираз по MoA), яка ознака CellProfiler відповідає якому спостереженню, поріг `|z| > 2`, дози `dose_recode >= 5` (≈ 3,3–10 мкМ), напрямок класу — коли з ним згодні ≥ 60 % сполук. Поруч із класами завжди стоять два фони: DMSO і вся бібліотека; напрямок, який поділяє вся бібліотека, клас не характеризує.

Це не ранжування і не висновок про сполуку X: це матеріал, з якого біологи правлять `configs/moa_classes.yaml`. `conflicts` — привід перечитати очікування, а не автоматично його переписати: A549 через 48 год може поводитися інакше, ніж MDA-MB-231.

Покриття п'яти класів бонусу (пошук за рядком у `Metadata_moa`):

| Клас | Сполук | Приклади в наборі |
|---|---|---|
| A — мікротрубочки (`tubulin`, `microtubule`) | 21 | paclitaxel, docetaxel |
| B — HDAC | 13 | — |
| C — топоізомерази | 19 | etoposide, camptothecin, doxorubicin |
| D — Aurora / PLK | 16 | alisertib, barasertib, volasertib |
| E — mTOR / синтез білка | 26 | sirolimus (rapamycin), everolimus, torin-1, homoharringtonine |

Nocodazole, vorinostat, trichostatin A, topotecan і cycloheximide за назвою в цьому батчі не знайдено — клас представлений іншими сполуками.

Обмеження, які мають потрапити в слайд: інша лінія (A549 проти MDA-MB-231), інше ПЗ (CellProfiler проти IN Carta), 1781 ознака проти 19. Порівнюємо **напрямок зміни окремих ознак** (площа ядра, інтенсивність ДНК тощо), а не вектори; назви на кшталт `Nuclei_AreaShape_Area` зіставляються з нашими вручну, за змістом.

## Інші набори

Порядок дій: перевірити розмір файлу, завантажити одну плашку в `data/external/`, подивитися схему, заповнити секцію `manifest` у конфізі (URL, прив'язаний до ревізії, дата, умови використання, чому саме ця плашка). Запуск запише розмір і SHA-256 у `dataset-manifest.json`.

```sh
uv run python -c 'import pyarrow.parquet as pq; print(pq.read_schema("data/external/ПЛАШКА.parquet"))'
uv run cellpainting inspect --config configs/external.yaml
```

Дані організаторів нікуди не викладаються і в git не потрапляють.
