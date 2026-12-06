"""CPU classifiers for aligned grayscale SEM crops. Class scores are log probabilities."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_NAMES = ("pixel_mlp", "cell_cnn")
INPUT_SIZE = (32, 64)


def _network(name, classes):
    if name == "pixel_mlp":
        return nn.Sequential(
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 32, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, classes),
        )
    if name == "cell_cnn":
        return nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, classes),
        )
    raise ValueError(f"Unknown model: {name}")


def _images(images):
    images = np.asarray(images)
    if images.ndim != 3 or min(images.shape[1:]) == 0:
        raise ValueError("Expected grayscale crops of shape (N, height, width).")
    if images.dtype != np.uint8:
        raise ValueError("Expected uint8 crops with intensities from 0 to 255.")
    return images


def _batch(crops, input_size=INPUT_SIZE):
    batch = torch.from_numpy(np.array(crops, copy=True, order="C")).float().unsqueeze(1)
    if batch.shape[-2:] != input_size:
        batch = F.interpolate(
            batch, size=input_size, mode="bilinear", align_corners=False, antialias=True
        )
    average = batch.mean(dim=(2, 3), keepdim=True)
    deviation = batch.std(dim=(2, 3), correction=0, keepdim=True)
    return ((batch - average) / deviation.clamp_min(3.0)).clamp(-5, 5)


@torch.inference_mode()
def _predict(model, images, classes, input_size=INPUT_SIZE):
    model.eval()
    result = np.empty((len(images), classes), dtype=np.float32)
    for start in range(0, len(images), 128):
        crops = images[start : start + 128]
        result[start : start + len(crops)] = model(_batch(crops, input_size)).log_softmax(1).numpy()
    return result


def _labels(labels, size):
    labels = np.asarray(labels)
    if labels.shape != (size,) or (size and not np.issubdtype(labels.dtype, np.integer)):
        raise ValueError("Expected an integer class ID for each crop.")
    return labels.astype(np.int64, copy=False)


def _train(name, images, labels, validation, val_labels, seed, input_size=INPUT_SIZE):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    counts = np.bincount(labels)
    classes = len(counts)
    weights = torch.as_tensor(np.sqrt(len(labels) / (classes * counts)), dtype=torch.float32)
    model = _network(name, classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0005)
    batch_size = min(96, max(8, len(labels) // 4))
    best_loss = np.inf
    best_epoch = 0
    history = []
    saved = None
    for epoch in range(1, 25):
        model.train()
        # Bound CPU time for large dies. Each epoch uses a new uniform permutation.
        order = rng.permutation(len(labels))[: 48 * batch_size]
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            inputs = _batch(images[ids], input_size)
            target = torch.from_numpy(labels[ids])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inputs), target, weight=weights)
            loss.backward()
            optimizer.step()

        if len(val_labels):
            predicted = _predict(model, validation, classes, input_size)
            true_class_losses = -predicted[np.arange(len(val_labels)), val_labels]
            sums = np.bincount(val_labels, weights=true_class_losses, minlength=classes)
            sizes = np.bincount(val_labels, minlength=classes)
            val_loss = float((sums[sizes > 0] / sizes[sizes > 0]).mean())
            history.append(val_loss)
            if val_loss < best_loss - 1e-5:
                best_loss, best_epoch = val_loss, epoch
                saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= 5:
                break
    if saved is not None:
        model.load_state_dict(saved)
    else:
        best_epoch = epoch
    return model, {"selected_epoch": best_epoch, "validation_macro_nll": history}


def fit_predict_neural(X_train, y_train, X_val, y_val, X_test, seed=42, model_dir=None):
    """Train both models; optionally write format-versioned PyTorch state dictionaries."""
    train, validation, test = map(_images, (X_train, X_val, X_test))
    labels = _labels(y_train, len(train))
    val_labels = _labels(y_val, len(validation))
    classes = np.unique(labels)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Training must contain at least two classes numbered from zero.")
    if np.any((val_labels < 0) | (val_labels >= len(classes))):
        raise ValueError("Validation contains a class absent from the training set.")
    if model_dir is not None:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

    scores = {}
    with torch.random.fork_rng(devices=[]):
        for name in MODEL_NAMES:
            model, history = _train(name, train, labels, validation, val_labels, seed)
            scores[name] = _predict(model, test, len(classes))
            if model_dir is not None:
                torch.save(
                    {
                        "version": 1,
                        "architecture": name,
                        "num_classes": len(classes),
                        "weights": model.state_dict(),
                        "seed": seed,
                        **history,
                    },
                    model_dir / f"{name}.pt",
                )
    return scores


def load_predict_neural(model_dir, X, method=None):
    """Load saved weights on CPU. Score columns follow the original integer class IDs."""
    images = _images(X)
    names = MODEL_NAMES if method is None else (method,)
    scores = {}
    for name in names:
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        checkpoint = torch.load(
            Path(model_dir) / f"{name}.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["version"] != 1 or checkpoint["architecture"] != name:
            raise ValueError(f"Unexpected checkpoint format for {name}.")
        classes = checkpoint["num_classes"]
        model = _network(name, classes)
        model.load_state_dict(checkpoint["weights"])
        input_size = tuple(checkpoint.get("input_hw", INPUT_SIZE))
        scores[name] = _predict(model, images, classes, input_size)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score SEM crops with saved neural classifiers.")
    parser.add_argument("--model-dir", required=True, help="directory with .pt files")
    parser.add_argument("--crops", required=True, help="uint8 N x H x W .npy file")
    parser.add_argument("--output", required=True, help="output .npz with class log probabilities")
    parser.add_argument("--method", choices=MODEL_NAMES)
    args = parser.parse_args()
    crops = np.load(args.crops, mmap_mode="r", allow_pickle=False)
    np.savez_compressed(args.output, **load_predict_neural(args.model_dir, crops, args.method))
