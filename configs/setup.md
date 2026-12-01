# Setup and reproduction

## Reported experimental environment

The manuscript reports Ubuntu 22.04, 18 CPU cores, an NVIDIA GeForce RTX 4090 with 24 GB GPU memory, 90 GB RAM, Python 3.10.14, PyTorch 2.6.0 and CUDA 12.6. The formal dataset comprises 4,200 training, 525 validation and 525 test image pairs.

## Python dependencies

Create an environment using Python 3.10.14 and install the PyTorch 2.6.0 build appropriate for the CUDA 12.6 environment, following the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/). Then install the main Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The requirements file is a starting dependency list, not a frozen copy of the experimental environment. Exact versions of packages other than PyTorch should be obtained from the original experiment environment. Additional dependencies of upstream model repositories must be installed according to their own requirements.

## External inputs and paths

The source files retain the research training and evaluation logic. Before running them, arrange the original supporting inputs under the repository checkout (or update the script path settings consistently). For example, from the checkout on Linux:

```bash
export GUIYU_ROOT="$PWD"
```

The formal trainer uses `exports/reviewed5250_20261027_v1` under GUIYU_ROOT and expects the appropriate input-mode YAML files and `paired_index.json`. The validation evaluator instead reads FORMAL_DATA (default: `data/formal50_20261104_v1` under GUIYU_ROOT) and saved experiment outputs under `runs/`. Set FORMAL_DATA to the actual validation-evaluation data directory and FORMAL_EVAL_OUTPUT to the desired output directory. These paths describe the scripts' existing interfaces, not a new dataset format.

| Required input | Purpose |
|---|---|
| Original dataset and paired index, including RGB, aligned depth, validity masks and annotations | Training, validation and test evaluation |
| `runtime/external/deimv2_source_provenance.json` | Identifies the original DEIMv2 source directory and commit |
| DEIMv2 source checkout at the actual experiment revision | Model and criterion construction |
| `runtime/external/D-FINE-956d1709314c` or consistently configured equivalent source path | Upstream dependency used by the research code |
| `runtime/weights/deimv2_pico_coco.safetensors` | Official COCO initialisation for Pico-series models |
| Original `tools/evaluate_paired_baselines.py` and `accepted5000_recovery.py` | Auxiliary data-loading and legacy IO utilities imported by the trainer |
| Original run checkpoints and/or prediction records | Evaluation and reproduction of reported results |

The upstream provenance record and auxiliary scripts listed above are not currently included at their expected repository paths. Use the original experiment files rather than substituting guessed versions or generated records. The template [deimv2_source_provenance.example.json](deimv2_source_provenance.example.json) describes the two required fields; copy it to the expected path and fill in the actual source directory and exact commit before running. The template itself is not provenance evidence.

The formal trainer and legacy adapter also have historical machine-specific paths and offline-cache settings. Review those settings in `src/formal_train.py`, `src/short20_deim_core.py` and the evaluation scripts for your installation. Keep the original code and data split used for the reported experiments intact.

## Training and evaluation

See [formal50.md](formal50.md) for the experimental protocol and commands. A fresh checkout alone does not contain the full training inputs. The saved-prediction evaluator can be used independently when the required reference and prediction JSON files are available:

```bash
python tools/evaluate_test_predictions.py --predictions predictions.json --references references.json --confidence 0.50
```

The dataset used in the study is available from the authors upon reasonable request, as stated in the README.
