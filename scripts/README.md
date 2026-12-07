# scripts

- run_extension.py: the sealed cohort runner. Refuses an existing output folder.
- analyze_extension.py: the sealed analysis and decision rule. analyze_extension_amend1.py (AMENDMENT-1.md) calls it unchanged and converts numpy scalars before writing.
- baseline_dev.py, power_check.py: the development slice and the cohort size check.
- with_receipt.py: runs a command and writes a gzip receipt.
