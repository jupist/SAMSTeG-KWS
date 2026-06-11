# SAMSTeG

SAMSTeG: A 16K-parameter noise-robust keyword spotting model for edge devices, combining Subspace-Aware Hybrid Dropout (SAHD) and Multi-Scale Temporal Gating (MSTG).

---

## Setup

### TensorFlow models (dscnn, tenet, crnn)

```bash
pip install -r requirements_tensorflow.txt
```

Or with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

### PyTorch models (samsteg, bc_resnet)

```bash
pip install -r requirements_pytorch.txt
```

For GPU support, append `--extra-index-url https://download.pytorch.org/whl/<CUDA_TAG>` (e.g. `cu121`, `cu124`, `cu128`). See https://pytorch.org/get-started/locally/ for your tag.

---

## Dataset

Download **Google Speech Commands v2** and extract into `archive_v2/` at the repo root:

```bash
# Download (Kaggle)
curl -L -o speech-commands-v2.zip \
  https://www.kaggle.com/api/v1/datasets/download/sylkaladin/speech-commands-v2

# Extract (use Python — standard unzip may fail on this zip64 archive)
python3 -c "
import zipfile, os
with zipfile.ZipFile('speech-commands-v2.zip') as z:
    z.extractall('archive_v2')
"
```

Then prepare the train/validation/test split:

```bash
python data/prepare_dataset.py
```

This creates `data_split_v2/` used by all models.

---

## Training

All models are run through `train.py`. The `--model` flag accepts one or more of:

| Model | Backend | Description |
|---|---|---|
| `samsteg` | PyTorch | SAMSTeG (SAHD + MSTG) — main model |
| `bc_resnet` | PyTorch | BC-ResNet-1.0 and 1.5 |
| `tenet` | TensorFlow | TENet-6-Narrow |
| `dscnn` | TensorFlow | DS-CNN-S |
| `crnn` | TensorFlow | CRNN-S |

```bash
# Train a single model
python train.py --model samsteg
python train.py --model bc_resnet

# Train multiple models
python train.py --model samsteg dscnn tenet

# Full pipeline: train → noise evaluation
python train.py --model samsteg dscnn tenet --evaluate

# Multiple independent runs (results saved automatically)
python train.py --model samsteg --evaluate --iterations 5

# Cache data in RAM for faster training (needs ~1.5 GB free)
python train.py --model samsteg --evaluate --iterations 5 --ram

# Custom output file
python train.py --model samsteg --evaluate --iterations 5 --output results/my_run.txt
```

---

## SAMSTeG Ablations

Ablations vary the activation functions or gating kernel configuration:

```bash
# Activation ablations
python train.py --model ablation_act_all_tanh
python train.py --model ablation_act_all_relu
python train.py --model ablation_act_grouped_relu

# Gating ablations
python train.py --model ablation_gate_none
python train.py --model ablation_gate_135
python train.py --model ablation_gate_1713
python train.py --model ablation_gate_15913

# Run with evaluation
python train.py --model ablation_act_all_relu ablation_gate_none --evaluate --iterations 5
```

---

## Standalone Evaluation

Re-evaluate an already-trained model without retraining:

```bash
python evaluate.py --model dscnn --keras checkpoints/dscnn_run1.keras
python evaluate.py --model tenet --keras checkpoints/tenet_run1_fused.keras
```

---

## Output

- **Checkpoints** are saved to `checkpoints/` 
- **Results** are saved to `results/`  when `--evaluate` or `--iterations > 1`.
