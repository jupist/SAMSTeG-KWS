"""Ablation — Gating: No gating (identity passthrough)."""
import torch
import torch.nn as nn
from samsteg.model import train as _base_train, SAMSTeGNet, NUM_CLASSES


class _NoGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _SAMSTeGNetNoGate(SAMSTeGNet):
    def __init__(self, num_classes=NUM_CLASSES, gating_config=None, stage_configs=None):
        super().__init__(num_classes=num_classes, stage_configs=stage_configs)
        self.gate = _NoGate()


def train(pth_path="checkpoints/ablation_gate_none.pth",
          do_evaluate=False, tmp_file=None, ram=False):
    import samsteg.model as _base
    _orig = _base.SAMSTeGNet
    _base.SAMSTeGNet = _SAMSTeGNetNoGate
    try:
        return _base_train(pth_path=pth_path, do_evaluate=do_evaluate,
                           tmp_file=tmp_file, ram=ram)
    finally:
        _base.SAMSTeGNet = _orig


if __name__ == "__main__":
    train(do_evaluate=True)
