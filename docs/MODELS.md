# Model weights

## 1. ImageNet-pretrained backbones (needed only to retrain)

`src/mri_reliability/models.py` loads these files from `$MRI_WEIGHTS_DIR` (default `weights/`). They are timm release files and are **not** redistributed here; they keep the timm/original licences.

| File name expected | timm model | SHA-256 |
|---|---|---|
| `resnet18_a1_0.pth` | ResNet-18, "ResNet strikes back" A1 recipe (`resnet18.a1_in1k`) | `d63eafa07a6e32a39d328e364f8c9f89d671444ecc7f02aa0f7eb8882af3dd29` |
| `efficientnet_b0_ra-3dd342df.pth` | EfficientNet-B0, RandAugment recipe (`efficientnet_b0.ra_in1k`) | `3dd342dfa1fee25ae65e7bbdf8998cad6e45d6e77e69d580f0bd14d3eeb0b3f3` |

The original timm release assets carry the first 8 hex digits of their SHA-256 in the file name (`…-d63eafa0.pth`, `…-3dd342df.pth`). After downloading, rename the files as in the table and check them with `sha256sum`. Weights downloaded through the Hugging Face hub under the same model name may be stored in a different format; use them only if their checksum matches.

## 2. Fine-tuned checkpoints (the paper's models)

The six fine-tuned checkpoints are **not** stored in git: there are 6 files, 16–43 MB each, about 230 MB in total. The scripts expect them at `results/<dataset>/models/<tag>.pt`. Their SHA-256 checksums are released in `results/sartaj/models/SHA256SUMS.txt` and `results/combined/models/SHA256SUMS.txt`, next to the training logs (`*_trainlog.json`: arguments and per-epoch loss/accuracy).

| Dataset | Tag | Size |
|---|---|---|
| SARTAJ | `resnet18_s0`, `resnet18_s1`, `resnet18_s2` | 43 MB each |
| Combined-7153 | `resnet18_s0`, `resnet18_s1` | 43 MB each |
| Combined-7153 | `efficientnet_b0_s0` | 16 MB |

**Download location: to be added by the authors** (for example a GitHub release asset or a Zenodo record with a DOI). Until then, the checkpoints are available from the authors on request.

After downloading:

```bash
mkdir -p results/sartaj/models results/combined/models   # already present in the repository
# copy the .pt files into the matching folders, then:
(cd results/sartaj/models && sha256sum -c SHA256SUMS.txt)
(cd results/combined/models && sha256sum -c SHA256SUMS.txt)
```

### What needs the checkpoints

| Needs checkpoints | Does not need checkpoints |
|---|---|
| `scripts/score.py` | everything computed from the released per-image outputs: `analyze.py`, `ensemble.py`, `supplementary_analysis.py`, `make_tables.py`, `verify_numbers*.py` |
| `pert_study.py`, `faithfulness.py`, `noise_shortcut.py` | all figures except the replay check in Fig. 10 |
| the replay check in `make_figures_v2.py` (Combined-7153 `resnet18_s0`) | |

If you prefer Git LFS to a release archive, see `.gitattributes`.
