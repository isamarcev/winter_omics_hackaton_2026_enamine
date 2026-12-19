"""Reference directions: what each mechanism class does in a public dataset.

Run on LINCS Cell Painting, this turns the expectations of the bonus from
recollection into a table: per class, the share of its annotated compounds
that raise or lower each observation, next to the control and whole-library
baselines, and next to what ``configs/moa_classes.yaml`` currently claims.

It ranks nothing and says nothing about compound X. Its output is what the
biologists edit the evidence book from.
"""

from __future__ import annotations

import logging

import pandas as pd

from cellpainting.bonus.moa_evidence import load_evidence_book
from cellpainting.bonus.reference import (
    CONFLICTS,
    CONTROL,
    LIBRARY,
    ReferenceSpec,
    class_directions,
    class_members,
    compare_with_expectations,
    compound_effects,
    direction_matrix,
    load_reference_spec,
)
from cellpainting.data.readers import read_table
from cellpainting.preprocessing.normalize import Normalizer
from cellpainting.preprocessing.pipeline import FittedPreprocessor
from cellpainting.preprocessing.select import SelectedFeatures
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow

logger = logging.getLogger(__name__)

NOT_USED = "not a reference feature"


@register_workflow("moa_reference")
def run(context: WorkflowContext) -> WorkflowResult:
    """Tabulate the direction of every observation for every mechanism class."""
    bonus, table = context.config.bonus, context.table
    spec = load_reference_spec(bonus.reference)
    effects = compound_effects(table.frame, spec)
    members = class_members(effects, spec)
    directions = class_directions(members, spec)
    checked = compare_with_expectations(directions, _expectations(bonus.classes))

    run_dir = context.run
    run_dir.table("moa-reference-directions.csv", directions)
    run_dir.table(
        "moa-reference-matrix.csv", direction_matrix(directions).reset_index(names="class_id")
    )
    run_dir.table("moa-reference-compounds.csv", _named(members, spec))
    run_dir.table("moa-reference-vs-expectations.csv", checked)

    preprocessor = _passthrough(context, spec)
    return WorkflowResult(
        metrics=_metrics(directions, checked, spec),
        processed=preprocessor.apply(table),
        preprocessor=preprocessor,
        notes=_notes(checked, spec),
        sidecars={"reference": bonus.reference, "moa_classes": bonus.classes},
    )


def _passthrough(context: WorkflowContext, spec: ReferenceSpec) -> FittedPreprocessor:
    """Keep only the reference features, untouched.

    The reference arrives normalized against its own controls; normalizing it
    again here would change the very values the directions are read from.
    """
    table = context.table
    dropped = {name: NOT_USED for name in table.features if name not in set(spec.features)}
    normalizer = Normalizer(context.config.preprocessing.normalization).fit(table, spec.features)
    return FittedPreprocessor(SelectedFeatures(spec.features, dropped), normalizer)


def _expectations(path: str) -> pd.DataFrame:
    """The evidence book as a flat table of class, observation and direction."""
    book = load_evidence_book(path)
    return pd.DataFrame(
        [
            {"class_id": item.id, "observation": entry.observation, "direction": entry.direction}
            for item in book.classes
            for entry in item.expects
        ],
        columns=["class_id", "observation", "direction"],
    )


def _named(members: pd.DataFrame, spec: ReferenceSpec) -> pd.DataFrame:
    """The class members with compound names, when a name table is configured."""
    treated = members[~members.class_id.isin([LIBRARY, CONTROL])].drop(columns="is_control")
    if not spec.names:
        return treated
    names = read_table(spec.names["file"])
    lookup = names.drop_duplicates(spec.names["key"]).set_index(spec.names["key"])
    named = treated.assign(name=treated.compound_id.map(lookup[spec.names["name"]]))
    leading = ["class_id", "class_label", "name", "compound_id"]
    return named[leading + [column for column in named.columns if column not in leading]]


def _metrics(directions: pd.DataFrame, checked: pd.DataFrame, spec: ReferenceSpec) -> dict:
    """How many compounds stand behind each class, and how the book fares."""
    sizes = directions.groupby("class_id", sort=False).compounds.max()
    control = directions[directions.class_id == CONTROL]
    return {
        "threshold": spec.threshold,
        "agreement": spec.agreement,
        "minimum_dose": spec.minimum_dose,
        "compounds_per_class": {str(key): int(value) for key, value in sizes.items()},
        "control_share_beyond_threshold": round(
            float((control.share_up + control.share_down).max()), 3
        ),
        "expectations": checked.verdict.value_counts().to_dict(),
        "directions": direction_matrix(directions).T.to_dict(),
    }


def _notes(checked: pd.DataFrame, spec: ReferenceSpec) -> str:
    """What the table is, and which expectations it does not bear out."""
    conflicts = checked.loc[checked.verdict == CONFLICTS]
    listed = ", ".join(f"{row.class_id}/{row.observation}" for row in conflicts.itertuples())
    conflict_note = (
        f" Референс суперечить очікуванням: {listed}."
        if listed
        else " Жодне записане очікування референсу не суперечить."
    )
    return (
        "Напрямки змін по класах механізму дії з референсного набору: медіана по дозах "
        f">= {spec.minimum_dose:g}, зміна — це |z| > {spec.threshold:g}, напрямок класу — "
        f"коли з ним згодні >= {spec.agreement:.0%} сполук."
        + conflict_note
        + " Інша лінія клітин і інше ПЗ: переноситься лише напрямок зміни ознаки з тим самим "
        "змістом, не профіль. Напрямок, який поділяє вся бібліотека, клас не характеризує."
    )
