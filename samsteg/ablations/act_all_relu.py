"""Ablation — Activation: All ReLU (grouped=relu, ungrouped=relu)."""
from samsteg.model import train as _base_train, _STAGE_CONFIGS

_STAGE_CONFIGS = [
    {**s, "grouped_activation": "relu", "ungrouped_activation": "relu"}
    for s in _STAGE_CONFIGS
]


def train(pth_path="checkpoints/ablation_act_all_relu.pth",
          do_evaluate=False, tmp_file=None, ram=False):
    return _base_train(pth_path=pth_path, do_evaluate=do_evaluate,
                       tmp_file=tmp_file, ram=ram, stage_configs=_STAGE_CONFIGS)


if __name__ == "__main__":
    train(do_evaluate=True)
