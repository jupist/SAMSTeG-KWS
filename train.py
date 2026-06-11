"""
Unified training and evaluation entry point.

Examples:
    # Train only
    python train.py --model dscnn
    python train.py --model dscnn tenet

    # Train + evaluate
    python train.py --model dscnn tenet --evaluate

    # Full pipeline, 5 iterations, save results
    python train.py --model dscnn tenet --evaluate --iterations 5

    # Custom iterations per run + custom output file
    python train.py --model dscnn --evaluate --iterations 3 --output results/dscnn_exp.txt
    python train.py --model tenet --evaluate --iterations 7
"""
import argparse
import os
import sys
import numpy as np
from datetime import datetime

# TF-based utilities — imported lazily so bc_resnet (PyTorch-only) works without TF installed
def _tf_imports():
    from noise_utils import BackgroundNoiseInjector
    from evaluate import benchmark_keras
    return BackgroundNoiseInjector, benchmark_keras

RESULTS_DIR = "./results"

W = 72  # output line width


# ---------------------------------------------------------------------------
# Per-model pipeline
# ---------------------------------------------------------------------------
def _run_model(model, run_idx, total_runs, do_evaluate, ram=False, tmp_file=None,
               model_kwargs=None):
    model_kwargs = model_kwargs or {}
    result = {"model": model, "run": run_idx}

    if model == "bc_resnet":
        return _run_bc_resnet(run_idx, do_evaluate, tmp_file=tmp_file)

    if model.startswith("ablation_"):
        return _run_samsteg_pth_ablation(model, run_idx, do_evaluate,
                                         tmp_file=tmp_file, ram=ram)

    if model == "dscnn":
        from other_models.dscnn.model import train
        keras_path = f"checkpoints/dscnn_run{run_idx}.keras"
        _, test_acc = train(keras_path=keras_path, ram=ram)

    elif model == "crnn":
        from other_models.crnn_s.model import train
        keras_path = f"checkpoints/crnn_run{run_idx}.keras"
        _, test_acc = train(keras_path=keras_path, ram=ram)

    elif model == "tenet":
        from other_models.tenet.model import train
        keras_path = f"checkpoints/tenet_run{run_idx}_fused.keras"
        _, test_acc = train(keras_path=keras_path, ram=ram)

    elif model == "samsteg":
        return _run_samsteg_pth(run_idx, do_evaluate, tmp_file=tmp_file, ram=ram,
                                model_kwargs=model_kwargs)

    result["keras_path"] = keras_path
    result["test_acc"]   = test_acc

    if do_evaluate:
        BackgroundNoiseInjector, benchmark_keras = _tf_imports()
        from evaluate import BG_NOISE_DIR as EVAL_BG_DIR, TEST_DIR as EVAL_TEST_DIR
        bg = BackgroundNoiseInjector(EVAL_BG_DIR)
        print(f"\n[{model.upper()}] Evaluating float32 Keras model...")
        result["eval_keras"] = benchmark_keras(keras_path, model, bg, tmp_file=tmp_file,
                                               test_dir=EVAL_TEST_DIR)

    return result


def _run_bc_resnet(run_idx, do_evaluate, tmp_file=None):
    from other_models.bc_resnet.model import train as bc_train

    pth_prefix = f"checkpoints/bc_resnet_run{run_idx}"
    if tmp_file:
        with open(tmp_file, "a") as f:
            f.write(f"\n[BC-ResNet  run {run_idx}]\n")

    bc_results = bc_train(
        pth_prefix=pth_prefix,
        tau_list=[1.0, 1.5],
        do_evaluate=do_evaluate,
        tmp_file=tmp_file,
    )

    accs    = [v["test_acc"] for v in bc_results.values()]
    avg_acc = sum(accs) / len(accs) if accs else 0.0

    return {
        "model":      "bc_resnet",
        "run":        run_idx,
        "test_acc":   avg_acc,
        "bc_results": bc_results,
        "keras_path": None,
    }


def _run_samsteg_pth(run_idx, do_evaluate, tmp_file=None, ram=False, model_kwargs=None):
    from samsteg.model import train as pth_train, _STAGE_CONFIGS

    model_kwargs = model_kwargs or {}
    pth_path = f"checkpoints/samsteg_run{run_idx}.pth"
    if tmp_file:
        with open(tmp_file, "a") as f:
            f.write(f"\n[SAMSTeG  run {run_idx}]\n")

    # Parse --gating flag
    gating_str = model_kwargs.get("gating", "1,5,9")
    if gating_str.lower() == "none":
        import torch.nn as nn
        import samsteg.model as _base
        from samsteg.model import SAMSTeGNet, NUM_CLASSES
        import torch

        class _NoGate(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class _Net(SAMSTeGNet):
            def __init__(self, num_classes=NUM_CLASSES, **kw):
                super().__init__(num_classes=num_classes, **kw)
                self.gate = _NoGate()

        _orig = _base.SAMSTeGNet
        _base.SAMSTeGNet = _Net
        try:
            pth_result = pth_train(pth_path=pth_path, do_evaluate=do_evaluate,
                                   tmp_file=tmp_file, ram=ram)
        finally:
            _base.SAMSTeGNet = _orig
    else:
        gating_config = [int(k) for k in gating_str.split(",")]

        # Parse --activation flag
        g_act = model_kwargs.get("grouped_activation", "tanh")
        u_act = model_kwargs.get("ungrouped_activation", "relu")
        stage_configs = None
        if g_act != "tanh" or u_act != "relu":
            stage_configs = [
                {**s, "grouped_activation": g_act, "ungrouped_activation": u_act}
                for s in _STAGE_CONFIGS
            ]

        pth_result = pth_train(
            pth_path=pth_path, do_evaluate=do_evaluate, tmp_file=tmp_file, ram=ram,
            gating_config=gating_config, stage_configs=stage_configs,
        )

    return {
        "model":       "samsteg",
        "run":         run_idx,
        "test_acc":    pth_result["test_acc"],
        "pth_results": {"SAMSTeG": pth_result},
        "keras_path":  None,
    }


# Ablation name → (module path relative to project root, default ckpt prefix)
_ABLATION_MAP = {
    "ablation_act_all_tanh":     ("samsteg.ablations.act_all_tanh",    "ablation_act_all_tanh"),
    "ablation_act_all_relu":     ("samsteg.ablations.act_all_relu",    "ablation_act_all_relu"),
    "ablation_act_grouped_relu": ("samsteg.ablations.act_grouped_relu","ablation_act_grouped_relu"),
    "ablation_gate_none":        ("samsteg.ablations.gate_none",       "ablation_gate_none"),
    "ablation_gate_135":         ("samsteg.ablations.gate_135",        "ablation_gate_135"),
    "ablation_gate_1713":        ("samsteg.ablations.gate_1713",       "ablation_gate_1713"),
    "ablation_gate_15913":       ("samsteg.ablations.gate_15913",      "ablation_gate_15913"),
    # ── Dropout ablations ───────────────────────────────────────────────────
    "ablation_dropout_none":     ("samsteg.ablations.dropout_none",    "ablation_dropout_none"),
    "ablation_dropout_standard": ("samsteg.ablations.dropout_standard","ablation_dropout_standard"),
    "ablation_dropout_grouped":  ("samsteg.ablations.dropout_grouped", "ablation_dropout_grouped"),
}


def _run_samsteg_pth_ablation(model, run_idx, do_evaluate, tmp_file=None, ram=False):
    import importlib
    mod_path, ckpt_prefix = _ABLATION_MAP[model]
    mod = importlib.import_module(mod_path)

    pth_path = f"checkpoints/{ckpt_prefix}_run{run_idx:02d}.pth"
    if tmp_file:
        with open(tmp_file, "a") as f:
            f.write(f"\n[{model}  run {run_idx}]\n")

    pth_result = mod.train(pth_path=pth_path, do_evaluate=do_evaluate,
                           tmp_file=tmp_file, ram=ram)
    return {
        "model":       model,
        "run":         run_idx,
        "test_acc":    pth_result["test_acc"],
        "pth_results": {model: pth_result},
        "keras_path":  None,
    }


# ---------------------------------------------------------------------------
# Results formatting
# ---------------------------------------------------------------------------
_MODEL_LABELS = {
    "dscnn": "DS-CNN", "crnn": "CRNN", "tenet": "TENet-6-Narrow",
    "samsteg": "SAMSTeG", "bc_resnet": "BC-ResNet",
    "ablation_act_all_tanh":     "Ablation: Act All-Tanh",
    "ablation_act_all_relu":     "Ablation: Act All-ReLU",
    "ablation_act_grouped_relu": "Ablation: Act Grouped-ReLU",
    "ablation_gate_none":        "Ablation: Gate None",
    "ablation_gate_135":         "Ablation: Gate {1,3,5}",
    "ablation_gate_1713":        "Ablation: Gate {1,7,13}",
    "ablation_gate_15913":       "Ablation: Gate {1,5,7,9,13}",
    "ablation_dropout_none":     "Ablation: Dropout None",
    "ablation_dropout_standard": "Ablation: Dropout Standard",
    "ablation_dropout_grouped":  "Ablation: Dropout Grouped",
}

def _hline(char="="):
    return char * W

def _fmt_run(result, total_runs):
    model_label = _MODEL_LABELS.get(result["model"], result["model"])
    lines = [f"\n[ {model_label}  —  Run {result['run']}/{total_runs} ]"]

    # ── BC-ResNet (PyTorch, per-tau breakdown) ───────────────────────────────
    if result["model"] == "bc_resnet" and "bc_results" in result:
        bc = result["bc_results"]
        for tau_str, tau_res in bc.items():
            lines.append(f"\n  BC-ResNet-{tau_str}")
            lines.append(f"  Clean test accuracy : {tau_res['test_acc'] * 100:.2f}%")
            lines.append(f"  Checkpoint          : {tau_res['pth_path']}")
            if tau_res.get("eval"):
                lines.append("")
                lines.append(f"  {'Noise':<20} {'SNR':<12} {'PyTorch (f32)':>14}")
                lines.append(f"  {'-'*20} {'-'*12} {'-'*14}")
                for noise_label, snr_dict in tau_res["eval"].items():
                    for snr_key, acc in snr_dict.items():
                        lines.append(
                            f"  {noise_label:<20} {snr_key:<12} {acc * 100:>13.2f}%"
                        )
        return "\n".join(lines)

    # ── SAMSTeG / ablations (PyTorch) ────────────────────────────────────────
    if "pth_results" in result:
        for variant, v_res in result["pth_results"].items():
            lines.append(f"\n  {variant}")
            lines.append(f"  Clean test accuracy : {v_res['test_acc'] * 100:.2f}%")
            lines.append(f"  Checkpoint          : {v_res['pth_path']}")
            if v_res.get("eval"):
                lines.append("")
                lines.append(f"  {'Noise':<20} {'SNR':<12} {'PyTorch (f32)':>14}")
                lines.append(f"  {'-'*20} {'-'*12} {'-'*14}")
                for noise_label, snr_dict in v_res["eval"].items():
                    for snr_key, acc in snr_dict.items():
                        lines.append(
                            f"  {noise_label:<20} {snr_key:<12} {acc * 100:>13.2f}%"
                        )
        return "\n".join(lines)

    # ── Keras models ─────────────────────────────────────────────────────────
    lines.append(f"  Clean test accuracy : {result['test_acc'] * 100:.2f}%")
    lines.append(f"  Keras model         : {result['keras_path']}")
    if "eval_keras" in result:
        lines.append("")
        lines.append(f"  {'Noise':<20} {'SNR':<12} {'Keras (f32)':>12}")
        lines.append(f"  {'-'*20} {'-'*12} {'-'*12}")
        for noise_type, snr_dict in result["eval_keras"].items():
            for snr_key, k_acc in snr_dict.items():
                lines.append(
                    f"  {noise_type:<20} {snr_key:<12} {k_acc * 100:>11.2f}%"
                )
    return "\n".join(lines)


def _fmt_summary(model, runs_data):
    label = _MODEL_LABELS.get(model, model)
    lines = [f"\n  {label}", f"  {'─'*(W-2)}"]

    # ── BC-ResNet (per-tau summary) ──────────────────────────────────────────
    if model == "bc_resnet":
        all_taus = sorted({tau for r in runs_data for tau in r.get("bc_results", {})})
        for tau_str in all_taus:
            tau_accs = [
                r["bc_results"][tau_str]["test_acc"]
                for r in runs_data
                if tau_str in r.get("bc_results", {})
            ]
            lines.append(
                f"  BC-ResNet-{tau_str:<5} clean : "
                f"{np.mean(tau_accs)*100:.2f}% ± {np.std(tau_accs)*100:.2f}%"
            )
            first_eval = next(
                (r["bc_results"][tau_str].get("eval")
                 for r in runs_data
                 if r["bc_results"].get(tau_str, {}).get("eval")),
                None,
            )
            if first_eval:
                lines.append(f"\n  BC-ResNet-{tau_str}  noise robustness")
                lines.append(f"  {'Noise':<20} {'SNR':<12} {'Mean':>8} {'± Std':>7}")
                lines.append(f"  {'-'*20} {'-'*12} {'-'*8} {'-'*7}")
                for noise_label, snr_dict in first_eval.items():
                    for snr_key in snr_dict:
                        accs = [
                            r["bc_results"][tau_str]["eval"][noise_label][snr_key]
                            for r in runs_data
                            if (r["bc_results"].get(tau_str, {}).get("eval")
                                and noise_label in r["bc_results"][tau_str]["eval"])
                        ]
                        if accs:
                            lines.append(
                                f"  {noise_label:<20} {snr_key:<12}"
                                f" {np.mean(accs)*100:>7.2f}% {np.std(accs)*100:>6.2f}%"
                            )
        return "\n".join(lines)

    # ── SAMSTeG / ablations summary ──────────────────────────────────────────
    if runs_data[0].get("pth_results"):
        all_variants = sorted({v for r in runs_data for v in r.get("pth_results", {})})
        for variant in all_variants:
            v_accs = [
                r["pth_results"][variant]["test_acc"]
                for r in runs_data
                if variant in r.get("pth_results", {})
            ]
            lines.append(
                f"  {variant:<20} clean : "
                f"{np.mean(v_accs)*100:.2f}% ± {np.std(v_accs)*100:.2f}%"
            )
            first_eval = next(
                (r["pth_results"][variant].get("eval")
                 for r in runs_data
                 if r["pth_results"].get(variant, {}).get("eval")),
                None,
            )
            if first_eval:
                lines.append(f"\n  {variant}  noise robustness")
                lines.append(f"  {'Noise':<20} {'SNR':<12} {'Mean':>8} {'± Std':>7}")
                lines.append(f"  {'-'*20} {'-'*12} {'-'*8} {'-'*7}")
                for noise_label, snr_dict in first_eval.items():
                    for snr_key in snr_dict:
                        accs = [
                            r["pth_results"][variant]["eval"][noise_label][snr_key]
                            for r in runs_data
                            if (r["pth_results"].get(variant, {}).get("eval")
                                and noise_label in r["pth_results"][variant]["eval"])
                        ]
                        if accs:
                            lines.append(
                                f"  {noise_label:<20} {snr_key:<12}"
                                f" {np.mean(accs)*100:>7.2f}% {np.std(accs)*100:>6.2f}%"
                            )
        return "\n".join(lines)

    # ── Keras models ─────────────────────────────────────────────────────────
    clean = [r["test_acc"] for r in runs_data]
    lines.append(
        f"  Clean test accuracy : "
        f"{np.mean(clean)*100:.2f}% ± {np.std(clean)*100:.2f}%"
    )

    if runs_data[0].get("eval_keras"):
        lines.append(f"\n  Keras f32")
        lines.append(f"  {'Noise':<20} {'SNR':<12} {'Mean':>8} {'± Std':>7}")
        lines.append(f"  {'-'*20} {'-'*12} {'-'*8} {'-'*7}")
        first = runs_data[0]["eval_keras"]
        for noise_type, snr_dict in first.items():
            for snr_key in snr_dict:
                accs = [
                    r["eval_keras"][noise_type][snr_key]
                    for r in runs_data
                    if r.get("eval_keras") and noise_type in r["eval_keras"]
                ]
                mean = np.mean(accs) * 100
                std  = np.std(accs)  * 100
                lines.append(
                    f"  {noise_type:<20} {snr_key:<12} {mean:>7.2f}% {std:>6.2f}%"
                )
    return "\n".join(lines)


def _write_results(output_path, models, total_runs, all_results, started_at, args):
    with open(output_path, "w") as f:
        def w(line=""):
            f.write(line + "\n")

        w(_hline())
        w("  SAMSTeG Baseline Benchmark")
        w(_hline())
        w(f"  Started    : {started_at}")
        w(f"  Finished   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        w(f"  Models     : {', '.join(_MODEL_LABELS.get(m, m) for m in models)}")
        w(f"  Iterations : {total_runs}")
        w(f"  Evaluated  : {'yes' if args.evaluate else 'no'}")
        w(f"  Output     : {output_path}")
        w(_hline())

        for run_idx in range(1, total_runs + 1):
            w(f"\n{'='*W}")
            w(f"  ITERATION {run_idx} / {total_runs}")
            w(f"{'='*W}")
            for model in models:
                result = next(r for r in all_results if r["model"] == model and r["run"] == run_idx)
                w(_fmt_run(result, total_runs))

        if total_runs > 1:
            w(f"\n{_hline()}")
            w(f"  SUMMARY  ({total_runs} iterations)")
            w(_hline())
            for model in models:
                runs_data = [r for r in all_results if r["model"] == model]
                w(_fmt_summary(model, runs_data))

        w(f"\n{_hline()}")
        w("  End of report")
        w(_hline())

    print(f"\n[Done] Results written to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate keyword-spotting models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model", dest="models",
        nargs="+",
        required=True,
        choices=[
            "dscnn", "crnn", "tenet", "samsteg", "bc_resnet",
            "ablation_act_all_tanh", "ablation_act_all_relu", "ablation_act_grouped_relu",
            "ablation_gate_none", "ablation_gate_135", "ablation_gate_1713", "ablation_gate_15913",
            "ablation_dropout_none", "ablation_dropout_standard", "ablation_dropout_grouped",
        ],
        metavar="MODEL",
        help=("One or more models: dscnn, crnn, tenet, samsteg, bc_resnet, "
              "ablation_act_all_tanh, ablation_act_all_relu, ablation_act_grouped_relu, "
              "ablation_gate_none, ablation_gate_135, ablation_gate_1713, ablation_gate_15913, "
              "ablation_dropout_none, ablation_dropout_standard, ablation_dropout_grouped"),
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run noise robustness evaluation after training",
    )
    parser.add_argument(
        "--iterations",
        nargs="?",
        const=5,
        default=1,
        type=int,
        metavar="N",
        help="Number of independent training runs (default 1; --iterations alone = 5)",
    )
    parser.add_argument(
        "--ram",
        action="store_true",
        help="Cache all audio in RAM after epoch 1 for faster subsequent epochs",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Save results to this file (auto-named in results/ if not set)",
    )

    # SAMSTeG-specific ablation flags
    parser.add_argument(
        "--gating",
        default="1,5,9",
        metavar="KERNELS",
        help='SAMSTeG gating kernel sizes: "none" or comma-separated (e.g. "1,5,9")',
    )
    parser.add_argument(
        "--dropout",
        default=None,
        choices=["no_dropout", "normal_dropout", "grouped_dropout", "hybrid_dropout"],
        help="SAMSTeG dropout strategy (default: hybrid_dropout)",
    )
    parser.add_argument(
        "--activation",
        default="tanh,relu",
        metavar="G,U",
        help='SAMSTeG activations as "grouped_act,ungrouped_act" (default: "tanh,relu")',
    )

    args = parser.parse_args()

    saves_output = args.evaluate or args.iterations > 1 or args.output is not None
    if saves_output:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        if args.output is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.output = os.path.join(RESULTS_DIR, f"benchmark_{ts}.txt")

    os.makedirs("checkpoints", exist_ok=True)

    # Build SAMSTeG-specific kwargs (ignored for other models)
    act_parts = [a.strip() for a in args.activation.split(",")]
    model_kwargs = {
        "gating":               args.gating,
        "dropout":              args.dropout,
        "grouped_activation":   act_parts[0] if len(act_parts) >= 1 else "tanh",
        "ungrouped_activation": act_parts[1] if len(act_parts) >= 2 else "relu",
    }

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*W}")
    print(f"  Models     : {', '.join(args.models)}")
    print(f"  Iterations : {args.iterations}")
    print(f"  Evaluate   : {args.evaluate}")
    if saves_output:
        print(f"  Output     : {args.output}")
    print(f"{'='*W}\n")

    tmp_file = None
    if saves_output and args.evaluate:
        tmp_file = args.output.replace(".txt", "_tmp.txt")
        with open(tmp_file, "w") as f:
            f.write(f"SAMSTeG benchmark in progress — started {started_at}\n")

    all_results = []
    for run_idx in range(1, args.iterations + 1):
        if args.iterations > 1:
            print(f"\n{'='*W}\n  ITERATION {run_idx} / {args.iterations}\n{'='*W}")
        if tmp_file:
            with open(tmp_file, "a") as f:
                f.write(f"\n{'='*W}\nITERATION {run_idx} / {args.iterations}\n{'='*W}\n")
        for model in args.models:
            result = _run_model(
                model, run_idx, args.iterations,
                args.evaluate,
                ram=args.ram,
                tmp_file=tmp_file,
                model_kwargs=model_kwargs,
            )
            all_results.append(result)

    if saves_output:
        _write_results(args.output, args.models, args.iterations, all_results, started_at, args)
        if tmp_file and os.path.exists(tmp_file):
            os.remove(tmp_file)
            print(f"[Done] Temp file removed: {tmp_file}")


if __name__ == "__main__":
    main()
