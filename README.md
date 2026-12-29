# Transformer Database Research

Can a system maintain shared context as records change and still recover the relationships a query needs? These CPU pilots test retrieval geometry before introducing learned transformer states. Labels measure classification. Agreement with dense top-ten neighbors measures a separate property.

[Experiment log and tier results](EXPERIMENTS.md) · [H003 protocol](H003.md)

## Run H004 on Windows

[H004 protocol](H004.md) · [All experiment results](EXPERIMENTS.md)

Use Python 3.12 x64 from the repository root. Run `.\Run-H004.cmd` in PowerShell. This installs binary dependencies, runs local tests, and downloads MNIST and Forest CoverType if absent. The optional `--small` switch runs only digits. Use `.\Run-H004.cmd --resume` to resume at a completed stage. Allow time for nine stages with 5,000 changes each. Return **H004-results.zip** after the final success message. For an aggregate table run `.\.venv\Scripts\python.exe tier_report.py H004-results.zip runs/H004-review.md`.

## Run H003 on Windows

From the repository root with Python 3.12 x64, run `.\Run-H003.cmd` in PowerShell. The launcher installs binary dependencies in .venv, runs the local regression suite, then benchmarks digits and MNIST. Use `.\Run-H003.cmd --small` for a digits-only check. Full runs download MNIST if needed. Return **H003-results.zip** after the final correctness message. The optional command below produces a local aggregate report.

```powershell
.\.venv\Scripts\python.exe tier_report.py H003-results.zip H003-review.md
```

## Run H002 on Windows

Use Python 3.12 x64 and PowerShell from the repository root. The launcher creates a local virtual environment, installs dependencies from PyPI and runs the tests first.

```powershell
.\Run-H002.cmd --small
.\Run-H002.cmd
```

The optional first command runs UCI digits. The second runs digits and MNIST, downloading the Keras MNIST archive on first use. Keep the machine otherwise idle. Use only a trusted local mnist.npz. Return **H002-results.zip** after the final correctness message. Check run.json for complete=true, 21 stages and 100 queries per stage. A digits-only checkpoint can remain after an interrupted full run. Move prior archives before rerunning. No automatic workflows or uploads.

For other platforms, use a fresh Python 3.12 environment.

```sh
python -m pip install "numpy>=2,<3" "scikit-learn>=1.5,<2" "matplotlib>=3.9,<4"
python -m unittest discover -s tests -v
python h002.py --small
```

## Experiments

* [H001 findings](h001/FINDINGS.md) and [original protocol](h001/README.txt). Run h001/Run-H001.cmd to repeat. H002 imports the original loader and ranking functions.
* [H002 protocol](H002.md). Separate the costs of routing, precision guarantees and mutable storage. A passing execution means the correctness checks completed. Research success has separate criteria.

Keep raw data, per-query logs, local environments and result archives outside version control. Use local validation only.
