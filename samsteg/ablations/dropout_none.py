"""Ablation — Dropout: No dropout at all."""
from samsteg.model import train as _base_train, _STAGE_CONFIGS

_STAGE_CONFIGS = [
    {**s, "k_groups_drop": 0, "ungrouped_drop_rate": 0.0}
    for s in _STAGE_CONFIGS
]


def train(pth_path="checkpoints/ablation_dropout_none.pth",
          do_evaluate=False, tmp_file=None, ram=False):
    return _base_train(pth_path=pth_path, do_evaluate=do_evaluate,
                       tmp_file=tmp_file, ram=ram, stage_configs=_STAGE_CONFIGS)


if __name__ == "__main__":
    train(do_evaluate=True)
