"""Train and evaluate the four Fashion-MNIST translation experiments."""

import argparse
import gzip
import hashlib
import json
import platform
import struct
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
MIRRORS = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://fashion-mnist.s3.eu-central-1.amazonaws.com/",
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
)
CLASSES = ("T恤", "长裤", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴")
VARIANTS = (("MLP", False), ("MLP", True), ("CNN", False), ("CNN", True))
SEEDS = (17, 29, 43)
MAGNITUDES = (0, 1, 2, 4, 6)
DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
OFFSETS = [(0, 0)] + [(d * y, d * x) for d in MAGNITUDES[1:] for y, x in DIRECTIONS]
SPLIT_SEED = 2026
AUGMENT_RADIUS = 3
SIZE = 28
EPOCHS = 8
BATCH_SIZE = 256
LEARNING_RATE = 0.001


def download_data(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = directory / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == checksum:
            continue
        failures = []
        for base in MIRRORS:
            try:
                request = Request(base + name, headers={"User-Agent": "FashionMNIST-CourseExperiment/1.0"})
                with urlopen(request, timeout=30) as response:
                    data = response.read()
                if hashlib.md5(data).hexdigest() != checksum:
                    raise ValueError("MD5 does not match the publisher's file")
                temporary = path.with_suffix(".part")
                temporary.write_bytes(data)
                temporary.replace(path)
                print(f"Downloaded {name}", flush=True)
                break
            except (OSError, URLError, ValueError) as error:
                failures.append(f"{base}: {error}")
        else:
            raise RuntimeError(f"Could not download {name}: {'; '.join(failures)}")


def read_split(directory, prefix, count):
    with gzip.open(directory / f"{prefix}-images-idx3-ubyte.gz", "rb") as stream:
        header = struct.unpack(">4I", stream.read(16))
        if header != (2051, count, SIZE, SIZE):
            raise ValueError(f"Unexpected image header: {header}")
        pixels = np.frombuffer(stream.read(), dtype=np.uint8).reshape(count, 1, SIZE, SIZE)
    with gzip.open(directory / f"{prefix}-labels-idx1-ubyte.gz", "rb") as stream:
        header = struct.unpack(">2I", stream.read(8))
        if header != (2049, count):
            raise ValueError(f"Unexpected label header: {header}")
        labels = np.frombuffer(stream.read(), dtype=np.uint8).astype(np.int64)
    if labels.shape != (count,) or np.any(labels >= len(CLASSES)):
        raise ValueError("Unexpected labels")
    return torch.from_numpy(pixels.copy()).float().div_(255), torch.from_numpy(labels)


def training_indices(labels):
    random = np.random.default_rng(SPLIT_SEED)
    train, validation = [], []
    for category in range(len(CLASSES)):
        indices = random.permutation(np.flatnonzero(labels.numpy() == category))
        validation.extend(indices[:500])
        train.extend(indices[500:])
    return torch.tensor(sorted(train)), torch.tensor(sorted(validation))


def make_model(name):
    if name == "MLP":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(7 * 7 * 32, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    ).to(memory_format=torch.channels_last)


def translation_lookup(radius):
    padded_size = SIZE + 2 * radius
    width = 2 * radius + 1
    axis = torch.arange(SIZE)
    positions = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            rows = (axis + radius - dy) * padded_size
            columns = axis + radius - dx
            positions.append((rows[:, None] + columns).flatten())
    return torch.stack(positions).reshape(width**2, SIZE**2)


def augment(images, lookup, generator):
    offset_ids = torch.randint(len(lookup), (len(images),), generator=generator)
    padded = F.pad(images, (AUGMENT_RADIUS,) * 4).flatten(1)
    return padded.gather(1, lookup[offset_ids]).reshape_as(images)


def translate(images, dy, dx):
    """Shift content down/right for positive offsets, crop edges and zero-fill."""
    if dy == 0 and dx == 0:
        return images
    shifted = torch.zeros_like(images)
    kept_y = slice(max(0, -dy), SIZE - max(dy, 0))
    kept_x = slice(max(0, -dx), SIZE - max(dx, 0))
    target_y = slice(max(0, dy), SIZE - max(-dy, 0))
    target_x = slice(max(0, dx), SIZE - max(-dx, 0))
    shifted[..., target_y, target_x] = images[..., kept_y, kept_x]
    return shifted


@torch.inference_mode()
def predict(model, images):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in images.split(BATCH_SIZE)])


def train_model(name, augmentation, seed, train, validation, epochs):
    torch.manual_seed(seed)
    model = make_model(name)
    order = torch.Generator().manual_seed(seed + 1000)
    offsets = torch.Generator().manual_seed(seed + 2000)
    lookup = translation_lookup(AUGMENT_RADIUS)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    train_images, train_labels = train
    val_images, val_labels = validation
    best_correct = -1
    history = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids in torch.randperm(len(train_labels), generator=order).split(BATCH_SIZE):
            images = train_images[ids]
            if augmentation:
                images = augment(images, lookup, offsets)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), train_labels[ids])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ids)
        correct = (predict(model, val_images) == val_labels).sum().item()
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_labels),
                        "val_accuracy": correct / len(val_labels)})
        if correct > best_correct:
            best_correct = correct
            best_epoch = epoch
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(f"{name} aug={int(augmentation)} seed={seed} epoch={epoch}/{epochs} "
              f"loss={history[-1]['train_loss']:.4f} val={correct / len(val_labels):.2%}", flush=True)

    model.load_state_dict(best_weights)
    return model, {"model": name, "augmentation": augmentation, "seed": seed,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "best_epoch": best_epoch, "training_seconds": time.perf_counter() - started,
                   "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="One epoch and one seed for a quick run")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    download_data(args.data_dir)
    if args.download_only:
        return
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    epochs, seeds = (1, SEEDS[:1]) if args.smoke else (EPOCHS, SEEDS)
    original_images, original_labels = read_split(args.data_dir, "train", 60000)
    test_images, test_labels = read_split(args.data_dir, "t10k", 10000)
    train_ids, val_ids = training_indices(original_labels)
    train = original_images[train_ids], original_labels[train_ids]
    validation = original_images[val_ids], original_labels[val_ids]
    del original_images, original_labels
    print(f"Train/validation/test: {len(train_ids)}/{len(val_ids)}/{len(test_labels)}", flush=True)

    models, records = [], []
    for name, augmentation in VARIANTS:
        for seed in seeds:
            model, record = train_model(name, augmentation, seed, train, validation, epochs)
            models.append(model)
            records.append(record)
    del train, validation

    predictions = np.empty((len(VARIANTS), len(seeds), len(OFFSETS), len(test_labels)), dtype=np.uint8)
    energy_kept = np.empty((len(OFFSETS), len(test_labels)), dtype=np.float32)
    original_energy = test_images.sum(dim=(1, 2, 3))
    for index, (dy, dx) in enumerate(OFFSETS):
        shifted = translate(test_images, dy, dx)
        retained = shifted.sum(dim=(1, 2, 3))
        energy_kept[index] = torch.where(original_energy > 0, retained / original_energy, 1).numpy()
        for run, model in enumerate(models):
            arm, repetition = divmod(run, len(seeds))
            predictions[arm, repetition, index] = predict(model, shifted).numpy()
        if index == 0 or index % len(DIRECTIONS) == 0:
            print(f"Evaluated {index + 1}/{len(OFFSETS)} offsets on {len(test_labels)} images", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "predictions.npz", predictions=predictions,
                        test_labels=test_labels.numpy(), offsets=np.array(OFFSETS), energy_kept=energy_kept)
    metadata = {"python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "os": platform.system(), "platform": platform.processor(),
                "threads": args.threads, "seeds": list(seeds), "epochs": epochs,
                "dataset_md5": FILES, "split_seed": SPLIT_SEED,
                "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                "augmentation_radius": AUGMENT_RADIUS, "runs": records}
    (args.output_dir / "training.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Results saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
