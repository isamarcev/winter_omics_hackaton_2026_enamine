"""Cell Painting hackathon starter.

Layout:

* ``contracts`` — the typed objects stages pass to each other
* ``config`` — typed configuration, one source of truth for every default
* ``data`` — reading, mapping and generating profile tables
* ``preprocessing`` — QC, aggregation, feature selection, normalization
* ``evaluation`` — splits, metrics, retrieval scoring
* ``models`` — candidate classifiers and the training loop
* ``workflows`` — one module per task, registered by name
* ``reporting`` — run directories, provenance, figures

Three registries exist for the things the briefing will change: metrics in
``evaluation.metrics``, models in ``models.registry`` and tasks in
``workflows.base``.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
