"""
BC-ResNet — volume-based background noise mixing (noise_amp ~ Uniform(0, 0.1)
for all classes including silence). SGD optimizer, label-smoothing=0.1.
"""
import math
import os
import glob
import random

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader


# ─── Robust audio I/O ─────────────────────────────────────────────────────────
def _load_wav(path: str) -> tuple[torch.Tensor, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr  # (C, T)
from tqdm import tqdm

# ─── Configuration ──────────────────────────────────────────────────────────────
SAMPLE_RATE  = 16000
N_MELS       = 40
N_FFT        = 512
WIN_LENGTH   = 480
HOP_LENGTH   = 160
BATCH_SIZE   = 64
EPOCHS       = 200
WARMUP_EPOCHS = 5
NUM_CLASSES  = 12
SPLIT_ROOT   = "./data_split_v2"
BG_NOISE_DIR = "./archive_v2/_background_noise_"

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


# ─── Noise utilities (PyTorch) — used only during evaluation ──────────────────
def _colored_noise(shape, color, device):
    white = torch.randn(shape, device=device)
    fft   = torch.fft.rfft(white)
    freqs = torch.arange(fft.shape[-1], device=device, dtype=torch.float32).clamp(min=1.0)
    scale = freqs.rsqrt() if color == "pink" else freqs.sqrt()
    return torch.fft.irfft(fft * scale, n=shape[-1])


def _add_noise_at_snr(wav, noise_type, snr_db, bg_noises, device):
    """SNR-based noise mixing used exclusively during evaluation."""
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


# ─── Background noise loader ───────────────────────────────────────────────────
def _load_bg_noises(noise_dir):
    files  = sorted(glob.glob(os.path.join(noise_dir, "*.wav")))
    noises = []
    for f in files:
        wav, _ = _load_wav(f)
        noises.append(wav.squeeze(0))
    if noises:
        print(f"[BC-ResNet] Loaded {len(noises)} background noise files")
    else:
        print(f"[BC-ResNet] No background noise found in {noise_dir}")
    return noises


# ─── Dataset ───────────────────────────────────────────────────────────────────
class GSCDataset(Dataset):
    def __init__(self, split, ram: bool = False,
                 is_train: bool = False, bg_noises: list | None = None):
        base           = os.path.join(SPLIT_ROOT, split)
        self.ram       = ram
        self.is_train  = is_train
        self.bg_noises = bg_noises or []
        self.data: list = []
        mode = "Loading into RAM" if ram else "Indexing lazily"
        print(f"[BC-ResNet] {mode} — split '{split}'...")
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
        print(f"[BC-ResNet] {split}: {len(self.data)} samples")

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


# ─── Augmentation ──────────────────────────────────────────────────────────────
def _spec_augment_batch(log_mel: torch.Tensor,
                        freq_mask_F: int = 7) -> torch.Tensor:
    """Single frequency mask per sample, no time masking — matches SAMSTeG augmentation level."""
    B, _, F, _ = log_mel.shape
    fmask = torch.ones(B, 1, F, 1)
    for b in range(B):
        f = random.randint(0, freq_mask_F)
        if f > 0:
            f0 = random.randint(0, max(0, F - f))
            fmask[b, 0, f0 : f0 + f, 0] = 0.0
    return log_mel * fmask.to(log_mel.device)


def _augment_wav(wav: torch.Tensor,
                 bg_noises: list,
                 device: torch.device) -> torch.Tensor:
    """Time shift (±100 ms) + volume-based background noise mixing — matches SAMSTeG augmentation level."""
    shift = int(random.uniform(-0.1, 0.1) * SAMPLE_RATE)
    wav   = torch.roll(wav, shifts=shift, dims=-1)
    if bg_noises and random.random() < 0.8:
        bg    = random.choice(bg_noises).to(device)
        start = random.randint(0, max(0, bg.shape[0] - wav.shape[-1]))
        chunk = bg[start : start + wav.shape[-1]]
        if chunk.shape[0] < wav.shape[-1]:
            chunk = torch.nn.functional.pad(chunk, (0, wav.shape[-1] - chunk.shape[0]))
        vol = random.uniform(0.0, 0.1)
        wav = wav + vol * chunk
    return wav.clamp(-1.0, 1.0)


# ─── Feature extraction ────────────────────────────────────────────────────────
def _make_mel_layer(device: torch.device) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    ).to(device)


def _to_log_mel(wav_batch: torch.Tensor,
                mel_layer: torchaudio.transforms.MelSpectrogram) -> torch.Tensor:
    return (mel_layer(wav_batch) + 1e-6).log().unsqueeze(1)


# ─── Model ─────────────────────────────────────────────────────────────────────
class SubSpectralNorm(nn.Module):
    def __init__(self, channels: int, spec_groups: int = 5):
        super().__init__()
        self.G  = spec_groups
        self.bn = nn.BatchNorm2d(channels * spec_groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, freq, T = x.shape
        assert freq % self.G == 0, f"freq dim {freq} not divisible by spec_groups {self.G}"
        x = x.view(B, C * self.G, freq // self.G, T)
        x = self.bn(x)
        return x.view(B, C, freq, T)


class BCResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, block_idx: int, stride: tuple):
        super().__init__()
        self.transition = (in_ch != out_ch)

        f2_layers: list[nn.Module] = []
        if self.transition:
            f2_layers += [
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch
        f2_layers += [
            nn.Conv2d(out_ch, out_ch, (3, 1),
                      stride=(stride[0], 1), padding=(1, 0),
                      groups=out_ch, bias=False),
            SubSpectralNorm(out_ch, spec_groups=5),
        ]
        self.f2 = nn.Sequential(*f2_layers)

        dilation = 2 ** block_idx
        self.avg_gpool = nn.AdaptiveAvgPool2d((1, None))
        self.f1 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, (1, 3),
                      stride=(1, stride[1]),
                      padding=(0, dilation),
                      dilation=(1, dilation),
                      groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.Dropout2d(p=0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x        = self.f2(x)
        aux      = x
        pooled   = self.avg_gpool(x)
        temporal = self.f1(pooled)
        x        = temporal + aux
        if not self.transition:
            x = x + shortcut
        return F.relu(x, inplace=True)


class BCResNets(nn.Module):
    def __init__(self, tau: float = 1.0, num_classes: int = NUM_CLASSES):
        super().__init__()
        b = int(tau * 8)
        c = [b * 2, b, int(b * 1.5), b * 2, int(b * 2.5), b * 4]
        n_blocks      = [2, 2, 4, 4]
        stride_stages = {1, 2}

        self.cnn_head = nn.Sequential(
            nn.Conv2d(1, c[0], 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(inplace=True),
        )

        self.stages = nn.ModuleList()
        for si, n in enumerate(n_blocks):
            stage: list[BCResBlock] = []
            in_ch = c[si]
            for bi in range(n):
                freq_stride = 2 if (si in stride_stages and bi == 0) else 1
                stage.append(
                    BCResBlock(in_ch, c[si + 1], bi, stride=(freq_stride, 1))
                )
                in_ch = c[si + 1]
            self.stages.append(nn.ModuleList(stage))

        self.classifier = nn.Sequential(
            nn.Conv2d(c[-2], c[-2], 5, padding=(0, 2), groups=c[-2], bias=False),
            nn.Conv2d(c[-2], c[-1], 1, bias=False),
            nn.BatchNorm2d(c[-1]),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(c[-1], num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn_head(x)
        for stage in self.stages:
            for block in stage:
                x = block(x)
        return self.classifier(x).flatten(1)


# ─── Training helpers ──────────────────────────────────────────────────────────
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


def _train_one_tau(tau: float,
                   device: torch.device,
                   train_loader: DataLoader,
                   val_loader: DataLoader,
                   test_loader: DataLoader,
                   bg_noises: list,
                   mel_layer: torchaudio.transforms.MelSpectrogram,
                   pth_path: str) -> tuple[nn.Module, float]:
    model_name = f"BC-ResNet-{tau}"
    model      = BCResNets(tau=tau).to(device)
    optimizer  = torch.optim.SGD(model.parameters(), lr=0.1,
                                  momentum=0.9, weight_decay=1e-3)

    def _lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = (epoch - WARMUP_EPOCHS) / (EPOCHS - WARMUP_EPOCHS)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[BC-ResNet] {model_name}  ({n_params:,} params)  →  {pth_path}")

    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for wav_batch, labels in tqdm(
                train_loader,
                desc=f"  epoch {epoch}/{EPOCHS}",
                leave=False):
            wav_batch = wav_batch.to(device)
            labels    = labels.to(device)

            log_mel = _to_log_mel(wav_batch, mel_layer)
            freq_mask_F = {1: 0, 1.5: 1, 2: 3, 3: 5, 6: 7, 8: 7}.get(tau, 7)
            if freq_mask_F > 0:
                log_mel = _spec_augment_batch(log_mel, freq_mask_F=freq_mask_F)

            optimizer.zero_grad()
            F.cross_entropy(model(log_mel), labels, label_smoothing=0.1).backward()
            optimizer.step()
        scheduler.step()

        val_acc = _eval_clean(model, val_loader, mel_layer, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), pth_path)
        if epoch % 10 == 0 or epoch == EPOCHS:
            print(f"  [{model_name}] epoch {epoch:>3}  val={val_acc*100:.2f}%  "
                  f"best={best_val_acc*100:.2f}%")

    model.load_state_dict(torch.load(pth_path, weights_only=True))
    test_acc = _eval_clean(model, test_loader, mel_layer, device)
    print(f"[BC-ResNet] {model_name}  test={test_acc*100:.2f}%")
    return model, test_acc


# ─── Noise robustness evaluation ───────────────────────────────────────────────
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
        log_mel  = _to_log_mel(wav_batch, mel_layer)
        preds    = model(log_mel).argmax(1)
        correct += (preds == lbl_batch).sum().item()
        total   += lbl_batch.size(0)
    return correct / total if total else 0.0


def _noise_benchmark(model: nn.Module,
                     test_loader: DataLoader,
                     bg_noises: list,
                     mel_layer: torchaudio.transforms.MelSpectrogram,
                     device: torch.device,
                     label: str = "",
                     tmp_file=None) -> dict:
    print(f"[BC-ResNet] Pre-loading test audio for {label} evaluation...")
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
            acc = _eval_noisy(model, audio_cache, labels_list,
                              noise_code, snr, bg_noises, mel_layer, device)
            key  = "Clean" if snr is None else f"{snr}dB"
            results[noise_label][key] = acc
            line = f"  {noise_label:<20} {key:<10} {acc * 100:.2f}%"
            print(line)
            if tmp_file:
                with open(tmp_file, "a") as fh:
                    fh.write(line + "\n")
    return results


# ─── Public interface ──────────────────────────────────────────────────────────
def train(pth_prefix: str = "checkpoints/bc_resnet",
          tau_list: list[float] | None = None,
          do_evaluate: bool = False,
          tmp_file=None,
          ram: bool = False) -> dict:
    if tau_list is None:
        tau_list = [1.0, 1.5]

    if not os.path.isdir(SPLIT_ROOT):
        from data.prepare_dataset import prepare
        prepare(source_dir="./archive_v2", target_dir=SPLIT_ROOT)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BC-ResNet] Device: {device}")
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

    results: dict[str, dict] = {}
    for tau in tau_list:
        pth_path      = f"{pth_prefix}_{tau}.pth"
        model, t_acc  = _train_one_tau(
            tau, device, train_loader, val_loader, test_loader,
            bg_noises, mel_layer, pth_path,
        )
        eval_results = None
        if do_evaluate:
            tag = f"BC-ResNet-{tau}"
            print(f"\n[BC-ResNet] Noise robustness sweep for {tag}...")
            if tmp_file:
                with open(tmp_file, "a") as fh:
                    fh.write(f"\n[{tag}]\n")
            eval_results = _noise_benchmark(
                model, test_loader, bg_noises, mel_layer, device,
                label=tag, tmp_file=tmp_file,
            )
        results[str(tau)] = {
            "test_acc": t_acc,
            "pth_path": pth_path,
            "eval":     eval_results,
        }

    return results
