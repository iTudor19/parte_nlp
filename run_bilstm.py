import os
import re
import argparse
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report


# -------------------------
# Utils
# -------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
WS_RE = re.compile(r"\s+")


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_text(s: str) -> str:
    s = str(s)
    s = s.lower()
    s = URL_RE.sub(" <url> ", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def simple_tokenize(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?|<url>|[^\w\s]", s.lower())


# -------------------------
# Vocab
# -------------------------
@dataclass
class Vocab:
    stoi: dict
    itos: list
    pad_id: int
    unk_id: int

    @staticmethod
    def build(texts: List[List[str]], max_size: int = 30000, min_freq: int = 1):
        freq = {}
        for toks in texts:
            for t in toks:
                freq[t] = freq.get(t, 0) + 1

        items = sorted(freq.items(), key=lambda x: (-x[1], x[0]))

        itos = ["<pad>", "<unk>"]
        for tok, c in items:
            if c < min_freq:
                continue
            if tok in ("<pad>", "<unk>"):
                continue
            itos.append(tok)
            if len(itos) >= max_size:
                break

        stoi = {t: i for i, t in enumerate(itos)}
        return Vocab(stoi=stoi, itos=itos, pad_id=stoi["<pad>"], unk_id=stoi["<unk>"])

    def encode(self, toks: List[str]) -> List[int]:
        return [self.stoi.get(t, self.unk_id) for t in toks]


# -------------------------
# Dataset
# -------------------------
class TextDataset(Dataset):
    def __init__(self, encoded: List[List[int]], labels: torch.Tensor):
        self.encoded = encoded
        self.labels = labels

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        return self.encoded[idx], self.labels[idx]


def collate_fn(batch, pad_id: int, max_len: int):
    seqs, labels = zip(*batch)

    B = len(seqs)
    x = torch.full((B, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.bool)

    for i, s in enumerate(seqs):
        s_tr = s[:max_len]
        x[i, :len(s_tr)] = torch.tensor(s_tr, dtype=torch.long)
        mask[i, :len(s_tr)] = True

    # labels can be scalar (subtask1) or vector (subtask2/3)
    if isinstance(labels[0], torch.Tensor) and labels[0].ndim > 0:
        y = torch.stack(labels, dim=0)
    else:
        y = torch.tensor(labels)
    return x, mask, y


# -------------------------
# Model
# -------------------------
class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        emb_dim: int = 300,
        hidden_size: int = 128,
        emb_dropout: float = 0.2,
        enc_dropout: float = 0.2,
        head_dropout: float = 0.3,
        multi_label: bool = False
    ):
        super().__init__()
        self.multi_label = multi_label

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(emb_dropout)

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=1,
            bidirectional=True,
            batch_first=True
        )

        self.enc_drop = nn.Dropout(enc_dropout)

        # mean+max pooling => 4H
        self.fc1 = nn.Linear(4 * hidden_size, 256)
        self.act = nn.ReLU()
        self.head_drop = nn.Dropout(head_dropout)
        self.fc2 = nn.Linear(256, num_labels)

    def forward(self, x, mask):
        e = self.emb_drop(self.emb(x))     # [B,L,E]
        out, _ = self.lstm(e)              # [B,L,2H]
        out = self.enc_drop(out)

        mask_f = mask.unsqueeze(-1).float()
        out_masked = out * mask_f
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = out_masked.sum(dim=1) / denom

        very_neg = torch.finfo(out.dtype).min
        out_for_max = out.masked_fill(~mask.unsqueeze(-1), very_neg)
        max_pool = out_for_max.max(dim=1).values

        h = torch.cat([mean_pool, max_pool], dim=1)  # [B,4H]
        h = self.fc1(h)
        h = self.act(h)
        h = self.head_drop(h)
        logits = self.fc2(h)
        return logits


# -------------------------
# Data loading
# -------------------------
def load_subtask_csv(data_root: str, subtask: int, lang: str = "eng") -> pd.DataFrame:
    path = os.path.join(data_root, f"subtask{subtask}", "train", f"{lang}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Nu găsesc fișierul: {path}\n"
            f"Asigură-te că ai structura: subtask{subtask}/train/{lang}.csv"
        )
    return pd.read_csv(path)


def extract_labels(df: pd.DataFrame, subtask: int) -> Tuple[torch.Tensor, List[str], bool]:
    if subtask == 1:
        if "polarization" not in df.columns:
            raise ValueError("Subtask1: lipsește coloana 'polarization'.")
        y = torch.tensor(df["polarization"].astype(int).values, dtype=torch.long)
        return y, ["Non-Polarized", "Polarized"], False

    if subtask == 2:
        cols = ["political", "racial/ethnic", "religious", "gender/sexual", "other"]
        for c in cols:
            if c not in df.columns:
                raise ValueError(f"Subtask2: lipsește coloana '{c}'.")
        y = torch.tensor(df[cols].fillna(0).astype(int).values, dtype=torch.float32)
        return y, cols, True

    if subtask == 3:
        cols = ["stereotype", "vilification", "dehumanization", "extreme_language", "lack_of_empathy", "invalidation"]
        for c in cols:
            if c not in df.columns:
                raise ValueError(f"Subtask3: lipsește coloana '{c}'.")
        y = torch.tensor(df[cols].fillna(0).astype(int).values, dtype=torch.float32)
        return y, cols, True

    raise ValueError("Subtask trebuie să fie 1, 2 sau 3.")


def compute_pos_weight(y_train: torch.Tensor) -> torch.Tensor:
    pos = y_train.sum(dim=0).clamp(min=1.0)
    neg = (y_train.shape[0] - y_train.sum(dim=0)).clamp(min=1.0)
    return (neg / pos).float()


# -------------------------
# Threshold tuning (per-label)
# -------------------------
@torch.no_grad()
def collect_val_probs(model, loader, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returnează:
      probs: [N, C] sigmoid probabilities
      true:  [N, C] int labels
    """
    model.eval()
    probs_all = []
    y_all = []
    for x, mask, y in loader:
        x, mask = x.to(device), mask.to(device)
        logits = model(x, mask)
        probs = torch.sigmoid(logits).cpu()
        probs_all.append(probs)
        y_all.append(y.cpu().int())
    return torch.cat(probs_all, dim=0), torch.cat(y_all, dim=0)


def tune_thresholds_per_label(
    probs: torch.Tensor,
    y_true: torch.Tensor,
    grid: Optional[List[float]] = None
) -> Tuple[List[float], float]:
    """
    Alege prag separat pt fiecare label care maximizează macro-F1 pe validation.
    Return:
      thresholds: list length C
      macro_f1: macro-F1 obținut cu acele praguri
    """
    if grid is None:
        # Grid FIN (pas 0.01) — important pt clase rare (subtask2)
        grid = [i / 100 for i in range(1, 100)]  # 0.01..0.99

    C = probs.shape[1]
    thresholds = []

    for c in range(C):
        best_t = 0.5
        best_f1 = -1.0
        y_c = y_true[:, c].numpy()
        p_c = probs[:, c].numpy()

        for t in grid:
            pred_c = (p_c >= t).astype(int)
            f1c = f1_score(y_c, pred_c, average="binary", zero_division=0)
            if f1c > best_f1:
                best_f1 = f1c
                best_t = t

        thresholds.append(best_t)

    preds = torch.zeros_like(y_true)
    for c, t in enumerate(thresholds):
        preds[:, c] = (probs[:, c] >= t).int()

    macro = f1_score(y_true.numpy(), preds.numpy(), average="macro", zero_division=0)
    return thresholds, float(macro)


# -------------------------
# Eval
# -------------------------
@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    multi_label: bool,
    label_names: List[str],
    threshold: float = 0.5,
    tuned_thresholds: Optional[List[float]] = None
) -> Tuple[float, str]:
    model.eval()
    all_true = []
    all_pred = []

    for x, mask, y in loader:
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        logits = model(x, mask)

        if not multi_label:
            preds = torch.argmax(logits, dim=1)
            all_true.append(y.cpu())
            all_pred.append(preds.cpu())
        else:
            probs = torch.sigmoid(logits).cpu()
            y_cpu = y.cpu().int()

            if tuned_thresholds is None:
                preds = (probs >= threshold).int()
            else:
                preds = torch.zeros_like(y_cpu)
                for c, t in enumerate(tuned_thresholds):
                    preds[:, c] = (probs[:, c] >= t).int()

            all_true.append(y_cpu)
            all_pred.append(preds)

    y_true = torch.cat(all_true, dim=0)
    y_pred = torch.cat(all_pred, dim=0)

    macro = f1_score(y_true.numpy(), y_pred.numpy(), average="macro", zero_division=0)

    if not multi_label:
        report = classification_report(
            y_true.numpy(), y_pred.numpy(),
            target_names=label_names,
            zero_division=0
        )
    else:
        report = classification_report(
            y_true.numpy(), y_pred.numpy(),
            zero_division=0
        )

    return float(macro), report


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--subtask", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--lang", type=str, default="eng")

    parser.add_argument("--max_vocab", type=int, default=30000)
    parser.add_argument("--min_freq", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=128)

    parser.add_argument("--emb_dim", type=int, default=300)
    parser.add_argument("--hidden_size", type=int, default=128)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument("--freeze_emb_epochs", type=int, default=2)
    parser.add_argument("--use_class_weights", action="store_true",
                        help="Doar pt subtask1: weights în CrossEntropy (imbalance).")

    # Thresholding controls (multi-label)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Prag global pt multi-label dacă nu folosești tune_thresholds.")
    parser.add_argument("--tune_thresholds", action="store_true",
                        help="Caută praguri per-label pe validation (subtask 2/3).")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    df = load_subtask_csv(args.data_root, args.subtask, args.lang)

    if "text" not in df.columns:
        raise ValueError("Nu există coloana 'text' în CSV.")
    texts_raw = df["text"].astype(str).tolist()
    texts = [simple_tokenize(preprocess_text(t)) for t in texts_raw]

    y_all, label_names, multi_label = extract_labels(df, args.subtask)
    num_labels = (y_all.shape[1] if multi_label else 2)

    idx = list(range(len(texts)))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=args.seed)

    texts_train = [texts[i] for i in train_idx]
    texts_val = [texts[i] for i in val_idx]

    if multi_label:
        y_train_t = y_all[train_idx].clone().float()
        y_val_t = y_all[val_idx].clone().float()
    else:
        y_train_t = y_all[train_idx].clone().long()
        y_val_t = y_all[val_idx].clone().long()

    vocab = Vocab.build(texts_train, max_size=args.max_vocab, min_freq=args.min_freq)

    enc_train = [vocab.encode(toks) for toks in texts_train]
    enc_val = [vocab.encode(toks) for toks in texts_val]

    train_ds = TextDataset(enc_train, y_train_t)
    val_ds = TextDataset(enc_val, y_val_t)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, vocab.pad_id, args.max_len)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, vocab.pad_id, args.max_len)
    )

    model = BiLSTMClassifier(
        vocab_size=len(vocab.itos),
        num_labels=num_labels,
        emb_dim=args.emb_dim,
        hidden_size=args.hidden_size,
        multi_label=multi_label
    ).to(device)

    # Loss
    if not multi_label:
        if args.use_class_weights:
            num0 = (y_train_t == 0).sum().item()
            num1 = (y_train_t == 1).sum().item()
            w0 = (num0 + num1) / max(num0, 1)
            w1 = (num0 + num1) / max(num1, 1)
            class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
            print(f"[INFO] Using class weights: w0={w0:.3f}, w1={w1:.3f}")
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
    else:
        pos_weight = compute_pos_weight(y_train_t).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_path = os.path.join(args.data_root, f"results_bilstm_subtask{args.subtask}.txt")

    best_macro = -1.0
    best_report = ""
    best_epoch = -1
    patience_left = args.patience

    # IMPORTANT: save best checkpoint weights
    best_state: Optional[Dict[str, torch.Tensor]] = None

    # for multi-label: store tuned thresholds based on best checkpoint
    tuned_thresholds: Optional[List[float]] = None
    tuned_macro: Optional[float] = None
    tuned_report: Optional[str] = None

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"BiLSTM RESULTS - Subtask {args.subtask}\n")
        f.write(f"Data root: {args.data_root}\n")
        f.write(f"Lang: {args.lang}\n")
        f.write(f"Vocab size: {len(vocab.itos)} (max={args.max_vocab}, min_freq={args.min_freq})\n")
        f.write(f"Max len: {args.max_len}\n")
        f.write(f"Emb dim: {args.emb_dim}, Hidden: {args.hidden_size}\n")
        f.write(f"Batch: {args.batch_size}, Epochs: {args.epochs}, LR: {args.lr}, WD: {args.weight_decay}\n")
        f.write(f"Multi-label: {multi_label}, Num labels: {num_labels}\n")
        f.write(f"Freeze emb epochs: {args.freeze_emb_epochs}\n")
        f.write(f"Use class weights (subtask1 only): {args.use_class_weights}\n")
        f.write(f"Threshold (global): {args.threshold}\n")
        f.write(f"Tune thresholds per-label: {args.tune_thresholds}\n")
        if multi_label:
            f.write("Label names: " + ", ".join(label_names) + "\n")
        f.write("-" * 95 + "\n\n")

        for epoch in range(1, args.epochs + 1):
            model.train()

            # freeze/unfreeze embeddings
            if epoch <= args.freeze_emb_epochs:
                model.emb.weight.requires_grad = False
            else:
                model.emb.weight.requires_grad = True

            total_loss = 0.0
            steps = 0

            for x, mask, y in train_loader:
                x, mask, y = x.to(device), mask.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)

                logits = model(x, mask)
                loss = criterion(logits, y)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                steps += 1

            avg_loss = total_loss / max(steps, 1)

            # evaluate (global threshold) — used for early stopping and best checkpoint selection
            val_macro, val_report = evaluate(
                model, val_loader, device,
                multi_label=multi_label,
                label_names=label_names,
                threshold=args.threshold,
                tuned_thresholds=None
            )

            msg = f"[Epoch {epoch:02d}] train_loss={avg_loss:.4f} | val_macro_f1={val_macro:.4f}"
            print(msg)
            f.write(msg + "\n")

            if val_macro > best_macro:
                best_macro = val_macro
                best_report = val_report
                best_epoch = epoch
                patience_left = args.patience

                # SAVE BEST CHECKPOINT (CPU tensors)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print("[INFO] Early stopping triggered.")
                    f.write("[INFO] Early stopping triggered.\n")
                    break

        # Load best checkpoint before doing threshold tuning (IMPORTANT FIX)
        if best_state is not None:
            model.load_state_dict(best_state)
            model.to(device)

        # Threshold tuning on the BEST checkpoint (not last epoch)
        if multi_label and args.tune_thresholds:
            probs, y_true = collect_val_probs(model, val_loader, device)
            thresholds, _ = tune_thresholds_per_label(probs, y_true)

            macro2, report2 = evaluate(
                model, val_loader, device,
                multi_label=True,
                label_names=label_names,
                threshold=args.threshold,
                tuned_thresholds=thresholds
            )

            tuned_thresholds = thresholds
            tuned_macro = macro2
            tuned_report = report2

        f.write("\n" + "-" * 95 + "\n")
        f.write(f"BEST VAL Macro-F1 (threshold={args.threshold}): {best_macro:.4f} (epoch {best_epoch})\n")
        f.write("\nClassification Report (best epoch, global threshold):\n")
        f.write(best_report + "\n")

        if multi_label and args.tune_thresholds and tuned_thresholds is not None:
            f.write("\n" + "-" * 95 + "\n")
            f.write("THRESHOLD TUNING (per-label on validation) — tuned on BEST checkpoint\n")
            f.write("Thresholds:\n")
            for name, t in zip(label_names, tuned_thresholds):
                f.write(f"  {name}: {t:.2f}\n")
            f.write(f"\nMacro-F1 with tuned thresholds: {tuned_macro:.4f}\n")
            f.write("\nClassification Report (tuned thresholds):\n")
            f.write(tuned_report + "\n")

    print(f"[DONE] Saved results to: {out_path}")


if __name__ == "__main__":
    main()
