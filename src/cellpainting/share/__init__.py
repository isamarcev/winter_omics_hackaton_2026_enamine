"""Read-only, password-protected dashboard over the runs directory.

The team's biologists open it through one tunnelled link: three directions,
their runs, the reports, and a comment thread on any element. Nothing here
runs the pipeline or any command on request; it only reads what ``RunDir``
already wrote and appends comments to a local file.
"""
