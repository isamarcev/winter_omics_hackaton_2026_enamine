"""The submission folder: a frozen, approved copy of the results.

``make submission`` copies the tables, figures and run metadata of the current
``latest`` real-data runs into ``submission/``, together with a manifest of
what was copied and a README generated from the copied numbers. Later pipeline
runs do not change it; only running the command again does.
"""
