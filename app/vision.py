"""Frozen ResNet18 patch embeddings with nearest-neighbour anomaly scoring."""
from pathlib import Path
import json

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
from torchvision import models, transforms

SIZE = 256
PATCH_GRID = 16
TRANSFORM = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def backbone():
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


@torch.no_grad()
def embedding(net, image):
    x = TRANSFORM(image.convert("RGB")).unsqueeze(0)
    x = net.relu(net.bn1(net.conv1(x)))
    x = net.maxpool(x)
    x = net.layer1(x)
    x = net.layer2(x)
    x = net.layer3(x)
    x = F.adaptive_avg_pool2d(x, (PATCH_GRID, PATCH_GRID))
    return x.squeeze(0).permute(1, 2, 0).reshape(-1, x.shape[1]).numpy()


def image_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})


def train(data_root, category, output, max_images=200, max_patches=12000, seed=42):
    root = Path(data_root) / category
    images = image_files(root / "train" / "good")
    if not images:
        raise ValueError(f"Aucune image dans {root / 'train' / 'good'}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(images), size=min(max_images, len(images)), replace=False)
    net = backbone()
    patches = np.concatenate([embedding(net, Image.open(images[i])) for i in chosen], axis=0)
    patches = patches[rng.choice(len(patches), size=min(max_patches, len(patches)), replace=False)]
    model = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean", n_jobs=-1).fit(patches)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "neighbors.joblib")
    metadata = {"category": category, "train_images": len(chosen), "memory_patches": len(patches), "seed": seed,
                "method": "ImageNet ResNet18 frozen features + nearest patch neighbor", "image_size": SIZE}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def predict(net, model, image):
    patches = embedding(net, image)
    distances = model.kneighbors(patches, return_distance=True)[0].reshape(PATCH_GRID, PATCH_GRID)
    heatmap = np.asarray(Image.fromarray(distances.astype("float32"), mode="F").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    return float(distances.max()), heatmap


def evaluate(data_root, category, output):
    root = Path(data_root) / category
    folder = Path(output)
    model = joblib.load(folder / "neighbors.joblib")
    net = backbone()
    paths = image_files(root / "test_public" / "good") + image_files(root / "test_public" / "bad")
    if not paths:
        raise ValueError(f"Aucune image dans {root / 'test_public'}")
    records, truth_pixels, score_pixels = [], [], []
    for path in paths:
        label = int(path.parent.name == "bad")
        score, heatmap = predict(net, model, Image.open(path))
        records.append({"path": str(path), "type": path.parent.name, "label": label, "score": score})
        if label == 0:
            mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
        else:
            mask_path = root / "test_public" / "ground_truth" / "bad" / f"{path.stem}_mask.png"
            if not mask_path.exists():
                continue
            mask = np.asarray(Image.open(mask_path).convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
        truth_pixels.append(mask.ravel()[::16])
        score_pixels.append(heatmap.ravel()[::16])
    y = np.array([r["label"] for r in records])
    s = np.array([r["score"] for r in records])
    metrics = {"images": len(records), "normal": int((y == 0).sum()), "anomaly": int((y == 1).sum()),
               "image_auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None,
               "image_average_precision": float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else None}
    if truth_pixels and len(np.unique(np.concatenate(truth_pixels))) == 2:
        metrics["pixel_auroc"] = float(roc_auc_score(np.concatenate(truth_pixels), np.concatenate(score_pixels)))
    validation = image_files(root / "validation" / "good")
    if validation:
        validation_scores = [predict(net, model, Image.open(p))[0] for p in validation]
        metrics["validation_good_count"] = len(validation_scores)
        metrics["validation_good_p95_threshold"] = float(np.quantile(validation_scores, .95))
        metrics["public_test_false_positive_rate_at_validation_p95"] = float(np.mean(s[y == 0] > metrics["validation_good_p95_threshold"])) if (y == 0).any() else None
    (folder / "evaluation.json").write_text(json.dumps({"metrics": metrics, "records": records}, indent=2), encoding="utf-8")
    return metrics
