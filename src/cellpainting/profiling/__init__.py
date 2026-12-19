"""Condition-level profiling: the six warm-up steps as separate functions.

Each module here answers one question about a condition and knows nothing
about the others, so the main analysis can swap any single step for a variant
without touching the strict warm-up path.
"""
