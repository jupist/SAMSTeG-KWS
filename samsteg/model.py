"""
SAMSTeG-PyTorch: SAMSTeG architecture ported to PyTorch.
Uses BC-ResNet's torchaudio preprocessing pipeline with SAMSTeG's mel params (32 bins).
Data loading, augmentation, and noise evaluation are identical to BC-ResNet.
Training: AdamW lr=0.001, weight_decay=1e-3, cosine decay, early stopping (patience=50).
"""
import os
import glob
import random

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ─── Configuration ────────────────────────────────────────────────────────────
SAMPLE_RATE  = 16000
N_MELS       = 32
N_FFT        = 400
WIN_LENGTH   = 400
HOP_LENGTH   = 160
BATCH_SIZE   = 64
EPOCHS       = 200
PATIENCE     = 50
NUM_CLASSES  = 12
SPLIT_ROOT   = "./data_split_v2"
BG_NOISE_DIR = "./archive_v2/_background_noise_"

LR_INIT      = 0.001
WEIGHT_DECAY = 1e-3
LABEL_SMOOTH = 0.1

LABEL_MAP = {
    "down": 0, "go": 1, "left": 2, "no": 3, "off": 4,
    "on": 5, "right": 6, "stop": 7, "up": 8, "yes": 9,
    "_unknown_": 10, "_silence_": 11,
}

_SNR_LEVELS = [20.0, 10.0, 5.0, 0.0]
_NOISE_SCENARIOS = [
    ("Clean",      None,         [None]),
    ("Gaussian",   "gaussian",   _SNR_LEVELS),
    ("Pink",       "pink",       _SNR_LEVELS),
    ("Blue",       "blue",       _SNR_LEVELS),
    ("Background", "background", _SNR_LEVELS),
]


# ─── Audio I/O ────────────────────────────────────────────────────────────────
def _load_wav(path: str) -> tuple[torch.Tensor, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


# ─── Noise utilities ──────────────────────────────────────────────────────────
def _colored_noise(shape, color, device):
    white = torch.randn(shape, device=device)
    fft   = torch.fft.rfft(white)
    freqs = torch.arange(fft.shape[-1], device=device, dtype=torch.float32).clamp(min=1.0)
    scale = freqs.rsqrt() if color == "pink" else freqs.sqrt()
    return torch.fft.irfft(fft * scale, n=shape[-1])


def _add_noise_at_snr(wav, noise_type, snr_db, bg_noises, device):
    if snr_db is None:
        return wav
    sig_pow = wav.pow(2).mean()
    if noise_type == "gaussian":
        noise = torch.randn_like(wav)
    elif noise_type in ("pink", "blue"):
        noise = _colored_noise(wav.shape, noise_type, device)
    elif noise_type == "background" and bg_noises:
        bg = random.choice(bg_noises).to(device)
        if bg.shape[0] >= wav.shape[-1]:
            start = random.randint(0, bg.shape[0] - wav.shape[-1])
            noise = bg[start : start + wav.shape[-1]]
        else:
            noise = F.pad(bg, (0, wav.shape[-1] - bg.shape[0]))
    else:
        return wav
    noise_pow = noise.pow(2).mean().clamp(min=1e-10)
    scale     = (sig_pow / (noise_pow * 10 ** (snr_db / 10.0))).sqrt()
    return (wav + scale * noise).clamp(-1.0, 1.0)


def _load_bg_noises(noise_dir):
    files  = sorted(glob.glob(os.path.join(noise_dir, "*.wav")))
    noises = []
    for f in files:
        wav, _ = _load_wav(f)
        noises.append(wav.squeeze(0))
    if noises:
        print(f"[SAMSTeG-Pth] Loaded {len(noises)} background noise files")
    else:
        print(f"[SAMSTeG-Pth] No background noise found in {noise_dir}")
    return noises


# ─── Augmentation ─────────────────────────────────────────────────────────────
def _augment_wav(wav: torch.Tensor, bg_noises: list, device: torch.device) -> torch.Tensor:
    shift = int(random.uniform(-0.1, 0.1) * SAMPLE_RATE)
    wav   = torch.roll(wav, shifts=shift, dims=-1)
    if bg_noises and random.random() < 0.8:
        noise_amp = random.uniform(0.0, 0.1)
        bg    = random.choice(bg_noises).to(device)
        start = random.randint(0, max(0, bg.shape[0] - wav.shape[-1]))
        noise = bg[start : start + wav.shape[-1]]
        if noise.shape[0] < wav.shape[-1]:
            noise = F.pad(noise, (0, wav.shape[-1] - noise.shape[0]))
        wav = wav + noise_amp * noise
    return wav.clamp(-1.0, 1.0)


def _spec_augment_batch(log_mel: torch.Tensor,
                        freq_mask_F: int = 4,
                        time_mask_T: int = 5) -> torch.Tensor:
    """SpecAugment: one frequency mask (up to freq_mask_F bins) + one time mask
    (up to time_mask_T frames) per sample. Input: (B, F, T)."""
    B, F, T = log_mel.shape
    fmask = torch.ones(B, F, 1, device=log_mel.device)
    tmask = torch.ones(B, 1, T, device=log_mel.device)
    for b in range(B):
        f = random.randint(0, freq_mask_F)
        if f > 0:
            f0 = random.randint(0, max(0, F - f))
            fmask[b, f0 : f0 + f, 0] = 0.0
        t = random.randint(0, time_mask_T)
        if t > 0:
            t0 = random.randint(0, max(0, T - t))
            tmask[b, 0, t0 : t0 + t] = 0.0
    return log_mel * fmask * tmask


# ─── Dataset ──────────────────────────────────────────────────────────────────
class GSCDataset(Dataset):
    def __init__(self, split: str, ram: bool = False,
                 is_train: bool = False, bg_noises: list | None = None):
        base           = os.path.join(SPLIT_ROOT, split)
        self.ram       = ram
        self.is_train  = is_train
        self.bg_noises = bg_noises or []
        self.data: list = []
        mode = "Loading into RAM" if ram else "Indexing lazily"
        print(f"[SAMSTeG-Pth] {mode} — split '{split}'...")
        for cls, idx in LABEL_MAP.items():
            cls_dir = os.path.join(base, cls)
            if not os.path.isdir(cls_dir):
                continue
            for f in tqdm(glob.glob(os.path.join(cls_dir, "*.wav")),
                          desc=f"  {cls}", leave=False):
                if ram:
                    wav, _ = _load_wav(f)
                    wav = wav.squeeze(0)
                    wav = (F.pad(wav, (0, SAMPLE_RATE - wav.shape[0]))
                           if wav.shape[0] < SAMPLE_RATE
                           else wav[:SAMPLE_RATE])
                    self.data.append((wav, idx))
                else:
                    self.data.append((f, idx))
        print(f"[SAMSTeG-Pth] {split}: {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        if self.ram:
            wav, idx = self.data[i]
        else:
            path, idx = self.data[i]
            wav, _ = _load_wav(path)
            wav = wav.squeeze(0)
            wav = (F.pad(wav, (0, SAMPLE_RATE - wav.shape[0]))
                   if wav.shape[0] < SAMPLE_RATE
                   else wav[:SAMPLE_RATE])
        if self.is_train:
            wav = _augment_wav(wav, self.bg_noises, torch.device("cpu"))
        return wav, idx


# ─── Feature extraction ───────────────────────────────────────────────────────
def _make_mel_layer(device: torch.device) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=20.0,
        f_max=7600.0,
    ).to(device)


def _to_log_mel(wav_batch: torch.Tensor,
                mel_layer: torchaudio.transforms.MelSpectrogram) -> torch.Tensor:
    """wav (B, T) → log-mel (B, N_MELS, frames). No unsqueeze — SAMSTeG uses 1D convs."""
    return (mel_layer(wav_batch) + 1e-6).log()


# ─── Model components ─────────────────────────────────────────────────────────
class SeparableConv1d(nn.Module):
    """Depthwise + pointwise Conv1d. Same as TF SeparableConv1D."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size,
                            padding=kernel_size // 2, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class SplitActivation(nn.Module):
    """Tanh for grouped channels, ReLU for the rest. Input: (B, C, T)."""
    _ACT = {"relu": F.relu, "tanh": torch.tanh}

    def __init__(self, grouped_fraction: float = 0.5, group_size: int = 4,
                 grouped_activation: str = "tanh", ungrouped_activation: str = "relu"):
        super().__init__()
        self.grouped_fraction     = grouped_fraction
        self.group_size           = group_size
        self.grouped_activation   = grouped_activation
        self.ungrouped_activation = ungrouped_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C         = x.shape[1]
        split_idx = (int(C * self.grouped_fraction) // self.group_size) * self.group_size
        if split_idx == 0:
            return self._ACT[self.ungrouped_activation](x)
        return torch.cat([
            self._ACT[self.grouped_activation](x[:, :split_idx]),
            self._ACT[self.ungrouped_activation](x[:, split_idx:]),
        ], dim=1)


class HybridDropout(nn.Module):
    """Structured group dropout + stochastic dropout on remaining channels. Input: (B, C, T)."""
    def __init__(self, grouped_fraction: float = 0.6, group_size: int = 4,
                 k_groups_drop: int = 1, ungrouped_drop_rate: float = 0.2):
        super().__init__()
        self.grouped_fraction    = grouped_fraction
        self.group_size          = group_size
        self.k_groups_drop       = k_groups_drop
        self.ungrouped_drop_rate = ungrouped_drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        B, C, T   = x.shape
        split_idx  = (int(C * self.grouped_fraction) // self.group_size) * self.group_size
        num_groups = split_idx // self.group_size

        if split_idx == 0 or num_groups <= self.k_groups_drop:
            return F.dropout(x, p=self.ungrouped_drop_rate, training=True)

        x_g = x[:, :split_idx].view(B, num_groups, self.group_size, T)
        num_keep    = num_groups - self.k_groups_drop
        _, keep_idx = torch.rand(B, num_groups, device=x.device).topk(num_keep, dim=1)
        keep_mask   = torch.zeros(B, num_groups, device=x.device)
        keep_mask.scatter_(1, keep_idx, 1.0)
        x_g = (x_g * keep_mask.view(B, num_groups, 1, 1) * (num_groups / num_keep)
               ).view(B, split_idx, T)

        x_u = F.dropout(x[:, split_idx:], p=self.ungrouped_drop_rate, training=True)
        return torch.cat([x_g, x_u], dim=1)


class SamstegBlock(nn.Module):
    """SeparableConv1d → BN → SplitActivation → HybridDropout → residual add."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 hybrid_config: dict | None = None):
        super().__init__()
        cfg = hybrid_config or {
            "grouped_fraction": 0.5, "group_size": 4,
            "k_groups_drop": 1, "ungrouped_drop_rate": 0.1,
            "grouped_activation": "tanh", "ungrouped_activation": "relu",
        }
        self.conv    = SeparableConv1d(in_ch, out_ch, kernel_size)
        self.bn      = nn.BatchNorm1d(out_ch)
        self.act     = SplitActivation(
            grouped_fraction=cfg["grouped_fraction"],
            group_size=cfg["group_size"],
            grouped_activation=cfg.get("grouped_activation", "tanh"),
            ungrouped_activation=cfg.get("ungrouped_activation", "relu"),
        )
        self.dropout = HybridDropout(
            grouped_fraction=cfg["grouped_fraction"],
            group_size=cfg["group_size"],
            k_groups_drop=cfg["k_groups_drop"],
            ungrouped_drop_rate=cfg["ungrouped_drop_rate"],
        )
        self.proj = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm1d(out_ch),
        ) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.proj(x) if self.proj is not None else x
        res = self.dropout(self.act(self.bn(self.conv(x))))
        return res + shortcut


class GatedBlock(nn.Module):
    """Multi-scale temporal gate: sum of k={1,5,9} Conv1d → BN → sigmoid → multiply."""
    def __init__(self, channels: int, kernel_sizes: list[int] | None = None):
        super().__init__()
        ks         = kernel_sizes or [1, 5, 9]
        self.convs = nn.ModuleList([
            nn.Conv1d(channels, 1, k, padding=k // 2, bias=False) for k in ks
        ])
        self.bn  = nn.BatchNorm1d(1)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = sum(conv(x) for conv in self.convs)   # (B, 1, T)
        return x * self.act(self.bn(gate))            # broadcast over C


# ─── Stage configs (progressive hybrid dropout) ───────────────────────────────
_STAGE_CONFIGS = [
    {"grouped_fraction": 0.25, "group_size": 4, "k_groups_drop": 0,
     "ungrouped_drop_rate": 0.05, "grouped_activation": "tanh", "ungrouped_activation": "relu"},
    {"grouped_fraction": 0.50, "group_size": 4, "k_groups_drop": 1,
     "ungrouped_drop_rate": 0.10, "grouped_activation": "tanh", "ungrouped_activation": "relu"},
    {"grouped_fraction": 0.75, "group_size": 4, "k_groups_drop": 1,
     "ungrouped_drop_rate": 0.15, "grouped_activation": "tanh", "ungrouped_activation": "relu"},
]


# ─── Model ────────────────────────────────────────────────────────────────────
class SAMSTeGNet(nn.Module):
    """
    SAMSTeG in PyTorch. Input: (B, N_MELS, T) log-mel spectrogram.
    Stem → 3× (SamstegBlock + MaxPool1d) → GatedBlock → GAP → classifier.
    """
    def __init__(self, num_classes: int = NUM_CLASSES,
                 gating_config: list[int] | None = None,
                 stage_configs: list[dict] | None = None):
        super().__init__()
        s1, s2, s3 = (stage_configs or _STAGE_CONFIGS)

        self.input_norm = nn.BatchNorm1d(N_MELS)

        self.stem = nn.Sequential(
            nn.Conv1d(N_MELS, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.Tanh(),
        )

        self.stage1 = SamstegBlock(32, 32, 9, hybrid_config=s1)
        self.pool1  = nn.MaxPool1d(2)
        self.stage2 = SamstegBlock(32, 64, 9, hybrid_config=s2)
        self.pool2  = nn.MaxPool1d(2)
        self.stage3 = SamstegBlock(64, 64, 9, hybrid_config=s3)
        self.pool3  = nn.MaxPool1d(2)

        self.gate = GatedBlock(64, kernel_sizes=gating_config or [1, 5, 9])

        self.gap     = nn.AdaptiveAvgPool1d(1)
        self.head_bn = nn.BatchNorm1d(64)
        self.drop    = nn.Dropout(0.1)
        self.fc      = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.gate(x)
        x = self.gap(x).squeeze(-1)
        x = self.drop(self.head_bn(x))
        return self.fc(x)


# ─── Evaluation helpers ───────────────────────────────────────────────────────
@torch.no_grad()
def _eval_clean(model: nn.Module,
                loader: DataLoader,
                mel_layer: torchaudio.transforms.MelSpectrogram,
                device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for wav_batch, labels in loader:
        log_mel = _to_log_mel(wav_batch.to(device), mel_layer)
        preds   = model(log_mel).argmax(1)
        correct += (preds == labels.to(device)).sum().item()
        total   += labels.size(0)
    return correct / total if total else 0.0


@torch.no_grad()
def _eval_noisy(model: nn.Module,
                audio_cache: list[torch.Tensor],
                labels_list: list[int],
                noise_type,
                snr_db,
                bg_noises: list,
                mel_layer: torchaudio.transforms.MelSpectrogram,
                device: torch.device,
                batch_size: int = 256) -> float:
    model.eval()
    correct = total = 0
    for i in range(0, len(audio_cache), batch_size):
        wav_batch = torch.stack(audio_cache[i : i + batch_size]).to(device)
        lbl_batch = torch.tensor(labels_list[i : i + batch_size], device=device)
        if snr_db is not None:
            wav_batch = torch.stack([
                _add_noise_at_snr(w, noise_type, snr_db, bg_noises, device)
                for w in wav_batch
            ])
        preds     = model(_to_log_mel(wav_batch, mel_layer)).argmax(1)
        correct  += (preds == lbl_batch).sum().item()
        total    += lbl_batch.size(0)
    return correct / total if total else 0.0


def _noise_benchmark(model: nn.Module,
                     test_loader: DataLoader,
                     bg_noises: list,
                     mel_layer: torchaudio.transforms.MelSpectrogram,
                     device: torch.device,
                     tmp_file=None) -> dict:
    print("[SAMSTeG-Pth] Pre-loading test audio for noise evaluation...")
    audio_cache, labels_list = [], []
    for wav_batch, labels in test_loader:
        audio_cache.extend(wav_batch.unbind(0))
        labels_list.extend(labels.tolist())

    results: dict[str, dict] = {}
    for noise_label, noise_code, snr_range in _NOISE_SCENARIOS:
        if noise_code == "background" and not bg_noises:
            continue
        results[noise_label] = {}
        for snr in snr_range:
            acc  = _eval_noisy(model, audio_cache, labels_list,
                               noise_code, snr, bg_noises, mel_layer, device)
            key  = "Clean" if snr is None else f"{snr}dB"
            results[noise_label][key] = acc
            line = f"  {noise_label:<20} {key:<10} {acc * 100:.2f}%"
            print(line)
            if tmp_file:
                with open(tmp_file, "a") as fh:
                    fh.write(line + "\n")
    return results


# ─── Training ─────────────────────────────────────────────────────────────────
def _train_model(device: torch.device,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 test_loader: DataLoader,
                 mel_layer: torchaudio.transforms.MelSpectrogram,
                 pth_path: str,
                 gating_config: list[int] | None = None,
                 stage_configs: list[dict] | None = None) -> tuple[nn.Module, float]:
    model     = SAMSTeGNet(gating_config=gating_config, stage_configs=stage_configs).to(device)
    n_params  = sum(p.numel() for p in model.parameters())
    print(f"\n[SAMSTeG-Pth] SAMSTeGNet  ({n_params:,} params)  →  {pth_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    patience_ctr = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for wav_batch, labels in tqdm(train_loader,
                                      desc=f"  epoch {epoch}/{EPOCHS}", leave=False):
            wav_batch = wav_batch.to(device)
            labels    = labels.to(device)
            log_mel   = _spec_augment_batch(_to_log_mel(wav_batch, mel_layer))
            optimizer.zero_grad()
            F.cross_entropy(model(log_mel), labels, label_smoothing=LABEL_SMOOTH).backward()
            optimizer.step()
        scheduler.step()

        val_acc = _eval_clean(model, val_loader, mel_layer, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_ctr = 0
            torch.save(model.state_dict(), pth_path)
        else:
            patience_ctr += 1

        if epoch % 10 == 0 or epoch == EPOCHS:
            print(f"  [SAMSTeG-Pth] epoch {epoch:>3}  val={val_acc*100:.2f}%  "
                  f"best={best_val_acc*100:.2f}%")

        if patience_ctr >= PATIENCE:
            print(f"  [SAMSTeG-Pth] Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(pth_path, weights_only=True))
    test_acc = _eval_clean(model, test_loader, mel_layer, device)
    print(f"[SAMSTeG-Pth] test={test_acc*100:.2f}%")
    return model, test_acc


# ─── Public interface ─────────────────────────────────────────────────────────
def train(pth_path: str = "checkpoints/samsteg.pth",
          do_evaluate: bool = False,
          tmp_file=None,
          ram: bool = False,
          gating_config: list[int] | None = None,
          stage_configs: list[dict] | None = None) -> dict:
    if not os.path.isdir(SPLIT_ROOT):
        from data.prepare_dataset import prepare
        prepare(source_dir="./archive_v2", target_dir=SPLIT_ROOT)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SAMSTeG-Pth] Device: {device}")
    bg_noises = _load_bg_noises(BG_NOISE_DIR)
    mel_layer = _make_mel_layer(device)

    train_ds = GSCDataset("train", ram=ram, is_train=True,  bg_noises=bg_noises)
    val_ds   = GSCDataset("valid", ram=ram, is_train=False, bg_noises=None)
    test_ds  = GSCDataset("test",  ram=ram, is_train=False, bg_noises=None)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=device.type == "cuda")
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              num_workers=4, pin_memory=device.type == "cuda")
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              num_workers=4, pin_memory=device.type == "cuda")

    os.makedirs("checkpoints", exist_ok=True)

    model, test_acc = _train_model(
        device, train_loader, val_loader, test_loader, mel_layer, pth_path,
        gating_config=gating_config, stage_configs=stage_configs,
    )

    eval_results = None
    if do_evaluate:
        print("\n[SAMSTeG-Pth] Noise robustness sweep...")
        if tmp_file:
            with open(tmp_file, "a") as fh:
                fh.write("\n[SAMSTeG-Pth]\n")
        eval_results = _noise_benchmark(model, test_loader, bg_noises, mel_layer,
                                        device, tmp_file=tmp_file)

    return {
        "test_acc": test_acc,
        "pth_path": pth_path,
        "eval":     eval_results,
    }
