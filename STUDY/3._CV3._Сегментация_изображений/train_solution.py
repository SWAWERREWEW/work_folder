"""Бинарная сегментация питомцев: обучение, графики, submission.csv, best_model.pt.

Метрика конкурса — средний по изображениям Dice на бинарных масках.
Тестовые картинки имеют размер 64x64, RLE — column-major (как в шаблоне курса).
"""

import argparse
import json
import os
import time

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# OpenCV не должен забирать все ядра у PyTorch во время обучения.
cv2.setNumThreads(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="Отладка: взять только N изображений")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--degrade",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Сжать кадр до 64px и вернуть к размеру сети, как на тесте (по умолчанию включено)",
    )
    parser.add_argument("--resume", action="store_true", help="Продолжить с best_model.pt")
    args, _ = parser.parse_known_args()
    return args


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def rle_encode(mask):
    """Column-major RLE, пары (start, length), индексация с 1. Пустая маска -> ''."""
    mask = np.asarray(mask).astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"Ожидалась маска HxW, получено {mask.shape}")
    if int(mask.sum()) == 0:
        return ""
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(int(x)) for x in runs)


def rle_decode(rle_string, shape):
    if not rle_string or str(rle_string).strip() in {"", "-1"}:
        return np.zeros(shape, dtype=np.uint8)
    rle = np.array(str(rle_string).split(), dtype=int)
    starts = rle[0::2] - 1
    lengths = rle[1::2]
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat[start:start + length] = 1
    return flat.reshape(shape, order="F")


def check_rle():
    rng = np.random.default_rng(0)
    for _ in range(30):
        mask = (rng.random((64, 64)) > 0.75).astype(np.uint8)
        decoded = rle_decode(rle_encode(mask), mask.shape)
        if not np.array_equal(mask, decoded):
            raise RuntimeError("RLE encode/decode не совпали")
    empty = rle_decode(rle_encode(np.zeros((64, 64), dtype=np.uint8)), (64, 64))
    if empty.sum() != 0:
        raise RuntimeError("Пустая маска закодировалась неверно")
    print("RLE roundtrip: OK")


def dice_score(pred, target):
    """Dice одного изображения. Обе пустые маски дают 1.0, как в условии."""
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target).astype(bool)
    inter = np.logical_and(pred, target).sum()
    total = pred.sum() + target.sum()
    if total == 0:
        return 1.0
    return float(2.0 * inter / total)


def mean_dice(preds, targets):
    return float(np.mean([dice_score(p, t) for p, t in zip(preds, targets)]))


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def forward(self, logits, target):
        return 0.5 * self.bce(logits, target) + 0.5 * self.dice(logits, target)


class PetDataset(Dataset):
    def __init__(self, images, masks, indices, transform):
        self.images = images
        self.masks = masks
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        augmented = self.transform(image=self.images[idx], mask=self.masks[idx])
        image = augmented["image"]
        mask = augmented["mask"]
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        mask = (mask > 0.5).float()
        return image, mask, idx


def build_transforms(img_size):
    train_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.06,
            scale_limit=0.15,
            rotate_limit=15,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.6,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), sigma_limit=(0.3, 1.2), p=0.2),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.25),
        # Имитация тестовых 64px: картинку сначала уменьшают, затем возвращают.
        A.Downscale(scale_range=(0.35, 0.75), p=0.45),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    eval_tf = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_tf, eval_tf


def binarize_mask(mask):
    """Два формата масок в train/masks.

    Oxford trimap: 1 — питомец, 2 — фон, 3 — граница. В маску объекта входят 1 и 3.
    Отдельные полутоновые маски (0–255) бинаризуются порогом 127.
    """
    if int(mask.max()) <= 3:
        return ((mask == 1) | (mask == 3)).astype(np.uint8) * 255
    return np.where(mask > 127, 255, 0).astype(np.uint8)


def resize_binary(mask_u8, size):
    # Маска уже 0/255: INTER_AREA корректно усредняет при уменьшении.
    resized = cv2.resize(mask_u8, (size, size), interpolation=cv2.INTER_AREA)
    return (resized > 127).astype(np.uint8)


def load_training_data(img_size, limit=0, degrade=False):
    img_dir = "train/images"
    mask_dir = "train/masks"
    names = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))
    if limit:
        names = names[:limit]

    images, masks, masks64 = [], [], []
    n_trimap = 0
    for name in tqdm(names, desc="Подготовка train"):
        image = cv2.cvtColor(cv2.imread(os.path.join(img_dir, name)), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(os.path.join(mask_dir, os.path.splitext(name)[0] + ".png"), cv2.IMREAD_GRAYSCALE)
        if image is None or raw is None:
            raise FileNotFoundError(name)
        if int(raw.max()) <= 3:
            n_trimap += 1
        binary = binarize_mask(raw)
        if degrade:
            image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
            image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        else:
            image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)
        images.append(image)
        masks.append(resize_binary(binary, img_size))
        masks64.append(resize_binary(binary, 64))

    masks64 = np.stack(masks64)
    fg = float(masks64.mean())
    print(
        f"Загружено {len(names)} пар (trimap: {n_trimap}, полутон: {len(names) - n_trimap}). "
        f"Доля объекта на 64px: {fg:.3f}",
        flush=True,
    )
    if not 0.15 <= fg <= 0.75:
        raise RuntimeError(f"Подозрительная доля объекта {fg:.3f}. Проверьте бинаризацию масок.")
    return names, images, masks, masks64


def split_indices(n, val_ratio=0.1, seed=42):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = max(1, int(round(n * val_ratio)))
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return train_idx, val_idx


def make_loader(images, masks, indices, transform, batch_size, shuffle, num_workers):
    dataset = PetDataset(images, masks, indices, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )


def probs_to_64(prob_batch):
    """prob_batch: (B, 1, H, W) numpy -> list of (64, 64) float."""
    out = []
    for prob in prob_batch:
        plane = prob[0] if prob.ndim == 3 else prob
        out.append(cv2.resize(plane, (64, 64), interpolation=cv2.INTER_LINEAR))
    return out


def batch_dice_from_logits(logits, masks):
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    targets = masks.detach().cpu().numpy()
    scores = []
    for prob64, target in zip(probs_to_64(probs), targets):
        target64 = cv2.resize(target[0], (64, 64), interpolation=cv2.INTER_AREA)
        scores.append(dice_score(prob64 > 0.5, target64 > 0.5))
    return scores


@torch.inference_mode()
def evaluate(model, loader, criterion, device, masks64):
    model.eval()
    losses = []
    scores = []
    stored = {}
    for images, masks, indices in tqdm(loader, desc="Валидация", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        losses.append(float(criterion(logits, masks).item()))
        probs = torch.sigmoid(logits).cpu().numpy()
        for prob64, idx in zip(probs_to_64(probs), indices.numpy()):
            idx = int(idx)
            stored[idx] = prob64
            scores.append(dice_score(prob64 > 0.5, masks64[idx]))
    return float(np.mean(losses)), float(np.mean(scores)), stored


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    scores = []
    for images, masks, _ in tqdm(loader, desc="Обучение", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
        scores.extend(batch_dice_from_logits(logits, masks))
    return float(np.mean(losses)), float(np.mean(scores))


def plot_history(history):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train")
    ax.plot(epochs, history["val_loss"], marker="o", label="Validation")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Потери")
    ax.set_title("Зависимость потерь от эпох")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("loss_vs_epochs.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_dice"], marker="o", label="Train Dice")
    ax.plot(epochs, history["val_dice"], marker="o", label="Validation Dice")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Dice")
    ax.set_title("Зависимость метрики Dice от эпох")
    ax.set_xticks(epochs)
    low = min(min(history["train_dice"]), min(history["val_dice"]))
    high = max(max(history["train_dice"]), max(history["val_dice"]))
    pad = max(0.01, (high - low) * 0.8)
    ax.set_ylim(max(0.0, low - pad), min(1.0, high + pad))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("metric_vs_epochs.png", dpi=140)
    plt.close(fig)


def fill_holes(mask):
    mask = mask.astype(np.uint8)
    if mask.sum() == 0 or mask.sum() == mask.size:
        return mask
    flood = mask.copy()
    ff_mask = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    seed = None
    height, width = mask.shape
    for y, x in ((0, 0), (0, width - 1), (height - 1, 0), (height - 1, width - 1)):
        if mask[y, x] == 0:
            seed = (x, y)
            break
    if seed is None:
        return mask
    cv2.floodFill(flood, ff_mask, seed, 2)
    holes = flood == 0
    filled = mask.copy()
    filled[holes] = 1
    return filled


def remove_small(mask, min_area):
    if min_area <= 0:
        return mask.astype(np.uint8)
    mask = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            out[labels == label] = 1
    return out


def apply_post(prob, threshold, holes, min_area, close):
    mask = (prob >= threshold).astype(np.uint8)
    if close:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if holes:
        mask = fill_holes(mask)
    mask = remove_small(mask, min_area)
    return mask


def search_postprocess(stored_probs, indices, masks64):
    """Подбор порога и лёгкой постобработки по валидации. Метрика — macro Dice."""
    thresholds = np.round(np.arange(0.30, 0.71, 0.02), 2)
    variants = []
    for holes in (False, True):
        for min_area in (0, 8, 16):
            for close in (False, True):
                variants.append((holes, min_area, close))

    best = {"dice": -1.0}
    targets = [masks64[idx] for idx in indices]
    probs = [stored_probs[idx] for idx in indices]
    for holes, min_area, close in variants:
        for threshold in thresholds:
            preds = [
                apply_post(prob, threshold, holes, min_area, close)
                for prob in probs
            ]
            score = mean_dice(preds, targets)
            if score > best["dice"]:
                best = {
                    "dice": score,
                    "threshold": float(threshold),
                    "holes": holes,
                    "min_area": int(min_area),
                    "close": close,
                }
    return best


def tta_probabilities(model, images):
    logits = model(images)
    flipped = torch.flip(images, dims=[3])
    logits_flipped = torch.flip(model(flipped), dims=[3])
    return torch.sigmoid(0.5 * (logits + logits_flipped))


@torch.inference_mode()
def collect_probs(model, loader, device, use_tta):
    model.eval()
    stored = {}
    for images, _, indices in loader:
        images = images.to(device)
        if use_tta:
            probs = tta_probabilities(model, images).cpu().numpy()
        else:
            probs = torch.sigmoid(model(images)).cpu().numpy()
        for prob64, idx in zip(probs_to_64(probs), indices.numpy()):
            stored[int(idx)] = prob64
    return stored


def load_test_images(img_size):
    test_dir = "test_64/images"
    names = sorted(f for f in os.listdir(test_dir) if f.lower().endswith(".jpg"))
    images = []
    shapes = []
    for name in names:
        image = cv2.cvtColor(cv2.imread(os.path.join(test_dir, name)), cv2.COLOR_BGR2RGB)
        shapes.append(image.shape[:2])
        resized = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        images.append(resized)
    return names, images, shapes


class TestDataset(Dataset):
    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.transform(image=self.images[idx])["image"]
        return image, idx


def predict_test(model, names, images, shapes, transform, device, batch_size, post_cfg, use_tta):
    loader = DataLoader(
        TestDataset(images, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    probs = {}
    model.eval()
    with torch.inference_mode():
        for batch, indices in tqdm(loader, desc="Предсказание test"):
            batch = batch.to(device)
            if use_tta:
                pred = tta_probabilities(model, batch).cpu().numpy()
            else:
                pred = torch.sigmoid(model(batch)).cpu().numpy()
            for plane, idx in zip(pred, indices.numpy()):
                probs[int(idx)] = plane[0]

    rows = []
    fg_ratios = []
    for idx, name in enumerate(names):
        height, width = shapes[idx]
        prob = cv2.resize(probs[idx], (width, height), interpolation=cv2.INTER_LINEAR)
        mask = apply_post(
            prob,
            post_cfg["threshold"],
            post_cfg["holes"],
            post_cfg["min_area"],
            post_cfg["close"],
        )
        fg_ratios.append(float(mask.mean()))
        rows.append({"FILE_NAME": name, "TARGET": rle_encode(mask)})
    print(
        f"Тест: средняя доля объекта {np.mean(fg_ratios):.3f}, "
        f"пустых масок {sum(r['TARGET'] == '' for r in rows)}"
    )
    return pd.DataFrame(rows)


def save_prediction_preview(model, names, images, shapes, transform, device, post_cfg):
    """Несколько тестовых картинок рядом с предсказанной маской."""
    model.eval()
    take = min(6, len(names))
    fig, axes = plt.subplots(2, take, figsize=(2.4 * take, 5))
    with torch.inference_mode():
        for col in range(take):
            tensor = transform(image=images[col])["image"].unsqueeze(0).to(device)
            prob = tta_probabilities(model, tensor).cpu().numpy()[0, 0]
            height, width = shapes[col]
            prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
            mask = apply_post(
                prob,
                post_cfg["threshold"],
                post_cfg["holes"],
                post_cfg["min_area"],
                post_cfg["close"],
            )
            axes[0, col].imshow(images[col])
            axes[0, col].set_title(names[col], fontsize=8)
            axes[1, col].imshow(mask, cmap="gray", vmin=0, vmax=1)
            axes[1, col].set_title(f"доля объекта {mask.mean():.2f}", fontsize=8)
            for ax in (axes[0, col], axes[1, col]):
                ax.axis("off")
    fig.suptitle("Примеры предсказаний на test_64")
    fig.tight_layout()
    fig.savefig("predictions_preview.png", dpi=140)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(42)
    check_rle()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}. Качество входа как у теста: {args.degrade}", flush=True)

    names, images, masks, masks64 = load_training_data(
        args.img_size, args.limit, degrade=args.degrade
    )
    train_idx, val_idx = split_indices(len(names))
    print(f"Train: {len(train_idx)}  Validation: {len(val_idx)}")

    train_tf, eval_tf = build_transforms(args.img_size)
    train_loader = make_loader(
        images, masks, train_idx, train_tf, args.batch_size, True, args.num_workers
    )
    val_loader = make_loader(
        images, masks, val_idx, eval_tf, args.batch_size, False, args.num_workers
    )

    # Проверка одного батча до долгого обучения.
    sample_images, sample_masks, _ = next(iter(train_loader))
    print(f"Батч: image {tuple(sample_images.shape)} mask {tuple(sample_masks.shape)} "
          f"mask mean {float(sample_masks.mean()):.3f}")

    model = smp.Unet(
        encoder_name="efficientnet-b1",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    ).to(device)
    if args.resume:
        previous = torch.load("best_model.pt", map_location=device)
        model.load_state_dict(previous["state_dict"])
        print(
            f"Загружены веса best_model.pt (эпоха {previous.get('epoch')}, "
            f"val Dice {previous.get('val_dice', 0):.4f})",
            flush=True,
        )
        encoder_lr, decoder_lr = 3e-5, 3e-4
    else:
        encoder_lr, decoder_lr = 1e-4, 1e-3
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": encoder_lr},
            {"params": model.decoder.parameters(), "lr": decoder_lr},
            {"params": model.segmentation_head.parameters(), "lr": decoder_lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "val_loss": [], "train_dice": [], "val_dice": []}
    best_dice = -1.0
    best_epoch = -1
    stale = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        train_loss, train_dice = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_dice, _ = evaluate(model, val_loader, criterion, device, masks64)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_dice)

        improved = val_dice > best_dice + 1e-4
        if improved:
            best_dice = val_dice
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_dice": val_dice,
                    "img_size": args.img_size,
                    "encoder": "efficientnet-b1",
                    "arch": "Unet",
                },
                "best_model.pt",
            )
        else:
            stale += 1

        print(
            f"Эпоха {epoch:02d}/{args.epochs} | "
            f"loss {train_loss:.4f}/{val_loss:.4f} | "
            f"dice {train_dice:.4f}/{val_dice:.4f} | "
            f"best {best_dice:.4f} (эп. {best_epoch}) | "
            f"{(time.time() - t_epoch) / 60:.1f} мин",
            flush=True,
        )
        with open("train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f)

        if stale >= args.patience and epoch >= 4:
            print(f"Ранняя остановка: val Dice не растёт {args.patience} эпох подряд.")
            break

    print(f"Обучение заняло {(time.time() - t_start) / 60:.1f} мин. Лучшая эпоха: {best_epoch}")
    plot_history(history)

    checkpoint = torch.load("best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    plain = collect_probs(model, val_loader, device, use_tta=False)
    tta = collect_probs(model, val_loader, device, use_tta=True)
    best_plain = search_postprocess(plain, val_idx, masks64)
    best_tta = search_postprocess(tta, val_idx, masks64)
    best_plain["tta"] = False
    best_tta["tta"] = True
    chosen = best_tta if best_tta["dice"] >= best_plain["dice"] else best_plain
    print(
        f"Валидация без TTA: {best_plain['dice']:.4f} порог {best_plain['threshold']:.2f} | "
        f"с TTA: {best_tta['dice']:.4f} порог {best_tta['threshold']:.2f}"
    )
    print(
        "Выбрано:",
        f"tta={chosen['tta']}",
        f"threshold={chosen['threshold']:.2f}",
        f"holes={chosen['holes']}",
        f"min_area={chosen['min_area']}",
        f"close={chosen['close']}",
        f"val Dice={chosen['dice']:.4f}",
        f"(~{chosen['dice'] * 100:.1f} баллов на валидации)",
    )

    checkpoint["threshold"] = chosen["threshold"]
    checkpoint["postprocess"] = {
        "holes": chosen["holes"],
        "min_area": chosen["min_area"],
        "close": chosen["close"],
        "tta": chosen["tta"],
    }
    checkpoint["val_dice_tuned"] = chosen["dice"]
    torch.save(checkpoint, "best_model.pt")

    test_names, test_images, test_shapes = load_test_images(args.img_size)
    submission = predict_test(
        model,
        test_names,
        test_images,
        test_shapes,
        eval_tf,
        device,
        args.batch_size,
        chosen,
        chosen["tta"],
    )
    submission.to_csv("submission.csv", index=False)
    print(f"Сохранено submission.csv, строк: {len(submission)}")
    save_prediction_preview(
        model, test_names, test_images, test_shapes, eval_tf, device, chosen
    )
    print("Сохранены best_model.pt, loss_vs_epochs.png, metric_vs_epochs.png, predictions_preview.png")


if __name__ == "__main__":
    main()
