#!/bin/sh
# Fastest proof that the whole chain still works. Used by `make smoke`.
set -eu
uv run --no-sync pytest -q tests/test_cli.py
