"""One-off: numbers behind the afternoon update of the biologists' report. Writes runs/research/.

Run from the repository root after ``make reproduce``:
    uv run python -m research.report_checks

Raw per-well values, percent change of the condition mean against the DMSO mean. Covers the
image background per channel, mean against total intensity per cell, cell shape, the chromatin
features named in the biologists' comments, and every feature of the bonus plate.
"""

import itertools
import logging

import pandas as pd

from research.common import OUT, configure_logging

logger = logging.getLogger(__name__)

MAIN = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
MAIN_PLATE_MAP = "data/raw/plate_map_main.csv"
BONUS = "data/bonus-task/CP_MDA_MB_231_summary_by_well_bonus_task.csv"
BONUS_PLATE_MAP = "data/raw/plate_map_bonus.csv"
CONTROL = "DMSO"
COUNT = "Nuclei Nuclei Count wv1"
CHANNELS = {"wv1": "ДНК", "wv2": "ER", "wv3": "РНК", "wv4": "AGP", "wv5": "мітохондрії"}
COMPOUNDS = ("Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3")
TOP_DOSE = "EC90"
ORDER = [f"{c} {d}" for c in COMPOUNDS for d in ("EC20", "EC50", TOP_DOSE)]
#: Intensity quantities of a channel: label and the name parts that pick the feature.
MEAN_MINUS_BACKGROUND = "Cells Intensity-Bckg"
INTENSITY_KINDS = {
    "фон зображення": "Cells Global Bckg Intensity",
    "середня інтенсивність у клітині": "Cells Intensity (Cell)",
    "сумарна інтенсивність на клітину": "Cells Total Intensity (Cell)",
    "середня мінус фон": MEAN_MINUS_BACKGROUND,
}
BACKGROUND_CHANNEL = "wv4"
SHAPE = (
    "Cells Elongation wv3",
    "Cells Form Factor wv3",
    "Cells Elongation wv5",
    "Cells Form Factor wv5",
    "Nuclei Elongation wv1",
    "Nuclei Form Factor wv1",
)
CHROMATIN = (
    "Nuclei Skewness wv1",
    "Nuclei Kurtosis wv1",
    "Nuclei Intensity CV wv1",
    "Nuclei Intensity wv1",
)
FEATURE_OBJECTS = ("Nuclei", "Cells", "Organelles")
BONUS_DOSES = ("EC20", "EC50", "EC80")
#: Control wells that pose as a condition when the noise of the bonus plate is estimated.
FAKE_CONDITION_WELLS = 3
NOISE_QUANTILE = 0.95


def load(path: str, plate_map: str) -> pd.DataFrame:
    """Raw per-well table with the condition of every well, indexed by well."""
    raw, plate = pd.read_csv(path), pd.read_csv(plate_map)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    return raw.merge(plate[["well_id", "condition_id"]], on="well_id").set_index("well_id")


def percent(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Percent change of each condition mean against the control mean."""
    means = frame.groupby("condition_id")[columns].mean()
    return 100 * (means / means.loc[CONTROL] - 1)


def intensity_features(names: list[str], kind: str, channel: str) -> list[str]:
    """Features of one intensity quantity in one channel, in table order."""
    if kind == MEAN_MINUS_BACKGROUND:
        return [n for n in names if n.startswith(kind) and "(Cell)" in n and channel in n]
    return [n for n in names if kind in n and channel in n]


def check_intensity(main: pd.DataFrame) -> None:
    """Background, mean, total and background-corrected intensity per channel."""
    names = list(main.columns)
    rows = []
    for channel, label in CHANNELS.items():
        for kind, parts in INTENSITY_KINDS.items():
            found = intensity_features(names, parts, channel)
            if found:
                change = percent(main, found[:1]).iloc[:, 0]
                row = {"channel": label, "quantity": kind, "feature": found[0]}
                rows.append({**row, **change[ORDER].round(1).to_dict()})
    intensity = pd.DataFrame(rows)
    intensity.to_csv(OUT + "report-checks-intensity.csv", index=False)
    logger.info("%s", intensity.drop(columns="feature").to_string())
    background = intensity_features(names, INTENSITY_KINDS["фон зображення"], BACKGROUND_CHANNEL)[0]
    per_well = main.groupby("condition_id")[background].apply(lambda v: [round(x) for x in v])
    shown = [CONTROL, *(f"{compound} {TOP_DOSE}" for compound in COMPOUNDS)]
    logger.info("background per well, %s: %s", background, per_well.loc[shown].to_dict())


def check_shape(main: pd.DataFrame) -> None:
    """Cell and nucleus shape and the chromatin features, condition means."""
    names = list(main.columns)
    shape = [n for n in names if n in SHAPE]
    chromatin = [n for n in names if n in CHROMATIN]
    means = main.groupby("condition_id")[shape + chromatin].mean().loc[[CONTROL, *ORDER]]
    means.round(3).to_csv(OUT + "report-checks-shape-chromatin.csv")
    logger.info("%s", percent(main, shape).loc[ORDER].round(1).to_string())
    logger.info("%s", means[chromatin].round(2).to_string())
    counts = main.groupby("condition_id")[COUNT].apply(list)
    logger.info("cell counts per well: %s", counts.to_dict())


def check_bonus(bonus: pd.DataFrame) -> None:
    """Every bonus feature against a noise threshold from held-out control wells."""
    features = [c for c in bonus.columns if c.split()[0] in FEATURE_OBJECTS]
    controls = list(bonus.index[bonus.condition_id == CONTROL])
    # why: control wells posing as a condition show nothing but noise, so the spread of
    # their "effects" is what a real condition has to exceed.
    fake = pd.DataFrame(
        [
            100
            * (
                bonus.loc[list(posing), features].mean()
                / bonus.loc[[w for w in controls if w not in posing], features].mean()
                - 1
            )
            for posing in itertools.combinations(controls, FAKE_CONDITION_WELLS)
        ]
    )
    table = pd.DataFrame({"noise_threshold_percent": fake.abs().quantile(NOISE_QUANTILE)})
    base = bonus.loc[controls, features].mean()
    for dose in BONUS_DOSES:
        own = bonus.loc[bonus.condition_id == f"Cmpd X {dose}", features]
        table[dose] = 100 * (own.mean() / base - 1)
        table[dose + "_min"] = 100 * (own.min() / base - 1)
        table[dose + "_max"] = 100 * (own.max() / base - 1)
        table[dose + "_beyond_noise"] = table[dose].abs() > table.noise_threshold_percent
    table.round(2).to_csv(OUT + "report-checks-bonus-features.csv", index_label="feature")
    shown = ["noise_threshold_percent", *BONUS_DOSES, *(d + "_beyond_noise" for d in BONUS_DOSES)]
    logger.info("%s", table[shown].round(1).to_string())


def main() -> None:
    """Run the three checks and write their tables."""
    configure_logging()
    main_plate = load(MAIN, MAIN_PLATE_MAP)
    check_intensity(main_plate)
    check_shape(main_plate)
    check_bonus(load(BONUS, BONUS_PLATE_MAP))


if __name__ == "__main__":
    main()
