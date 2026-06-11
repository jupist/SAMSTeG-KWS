"""Ablation — Dropout: Fully grouped dropout only (no stochastic tail)."""
from samsteg.model import train as _base_train, _STAGE_CONFIGS

# grouped_fraction=1.0 routes all channels through the structured group-drop
# path; ungrouped_drop_rate=0.0 disables the stochastic tail entirely.
_STAGE_CONFIGS = [
    {**s, "grouped_fraction": 1.0, "ungrouped_drop_rate": 0.0}
    for s in _STAGE_CONFIGS
]


def train(pth_path="checkpoints/ablation_dropout_grouped.pth",
          do_evaluate=False, tmp_file=None, ram=False):
    return _base_train(pth_path=pth_path, do_evaluate=do_evaluate,
                       tmp_file=tmp_file, ram=ram, stage_configs=_STAGE_CONFIGS)


if __name__ == "__main__":
    train(do_evaluate=True)
