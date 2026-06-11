"""Ablation — Dropout: Standard stochastic dropout (no grouping)."""
from samsteg.model import train as _base_train, _STAGE_CONFIGS

# grouped_fraction=0.0 forces split_idx=0 in HybridDropout, which falls back
# to plain F.dropout over all channels at ungrouped_drop_rate.
_STAGE_CONFIGS = [
    {**s, "grouped_fraction": 0.0, "k_groups_drop": 0}
    for s in _STAGE_CONFIGS
]


def train(pth_path="checkpoints/ablation_dropout_standard.pth",
          do_evaluate=False, tmp_file=None, ram=False):
    return _base_train(pth_path=pth_path, do_evaluate=do_evaluate,
                       tmp_file=tmp_file, ram=ram, stage_configs=_STAGE_CONFIGS)


if __name__ == "__main__":
    train(do_evaluate=True)
