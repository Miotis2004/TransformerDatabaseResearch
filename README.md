# Transformer Database Research

Can a system maintain shared context as records change and still recover the relationships a query needs? These CPU pilots test retrieval geometry before introducing learned transformer states. Labels measure classification. Agreement with dense top-ten neighbors measures a separate property.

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
