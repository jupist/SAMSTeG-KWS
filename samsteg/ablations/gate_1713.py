"""Ablation — Gating: kernel sizes {1, 7, 13}."""
from samsteg.model import train as _base_train


def train(pth_path="checkpoints/ablation_gate_1713.pth",
          do_evaluate=False, tmp_file=None, ram=False):
    return _base_train(pth_path=pth_path, do_evaluate=do_evaluate,
                       tmp_file=tmp_file, ram=ram, gating_config=[1, 7, 13])


if __name__ == "__main__":
    train(do_evaluate=True)
