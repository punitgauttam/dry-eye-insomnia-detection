"""Frozen, label-free image representations for the nested-CV experiments.

For every participant and image slot (meibography upper lid, meibography lower lid,
ocular redness, tear meniscus) this script stores:

* DINOv2-small CLS embeddings (384-d, facebook/dinov2-small)
* CLIP ViT-B/32 image embeddings (512-d, openai/clip-vit-base-patch32)
* EfficientNet-B0 ImageNet global-average-pool features (1280-d, torchvision)
* crude meibography texture proxies (no tarsal-plate segmentation is available,
  so these are whole-image ridge/bright-structure statistics, NOT gland dropout)

No labels are read, so computing these once outside the cross-validation loop does not
leak outcome information. PCA and every supervised step happen inside the CV folds
(scripts/nested_cv_experiments.py).

Output: data/processed/embeddings/<name>.npz  (git-ignored; derived from the dataset)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "reports" / "image_inventory_detailed.csv"
OUT = ROOT / "data" / "processed" / "embeddings"
SLOTS = [("Meibography", "UPPER"), ("Meibography", "LOWER"), ("Ocular_Redness", None), ("Tear_Meniscus_Height", None)]
SLOT_NAMES = ["meibo_upper", "meibo_lower", "redness", "tear_meniscus"]


def image_table() -> pd.DataFrame:
    inv = pd.read_csv(INVENTORY)
    rows = []
    for pid in sorted(inv["candidate_participant_id"].astype(int).unique()):
        sub = inv[inv["candidate_participant_id"] == pid]
        paths = []
        for modality, lid in SLOTS:
            m = sub[sub["modality_folder"] == modality]
            if lid is not None:
                m = m[m["eyelid"].astype(str).str.upper() == lid]
            if len(m) != 1:
                raise ValueError(f"Participant {pid}: expected one {modality}/{lid} image, found {len(m)}")
            paths.append(ROOT / Path(str(m.iloc[0]["relative_path"]).replace("\\", "/")))
        rows.append({"participant_id": pid, **dict(zip(SLOT_NAMES, paths))})
    return pd.DataFrame(rows)


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def embed_all(table: pd.DataFrame, encode, dim: int) -> np.ndarray:
    out = np.zeros((len(table), len(SLOT_NAMES), dim), dtype=np.float32)
    for i, row in table.iterrows():
        for j, slot in enumerate(SLOT_NAMES):
            out[i, j] = encode(load_rgb(row[slot]))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(table)} participants")
    return out


def dinov2_encoder():
    import torch
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").eval()

    def encode(img):
        with torch.no_grad():
            out = model(**proc(images=img, return_tensors="pt"))
        return out.last_hidden_state[0, 0].numpy()
    return encode, 384


def clip_encoder():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()

    def encode(img):
        with torch.no_grad():
            pixel = proc(images=img, return_tensors="pt")["pixel_values"]
            feats = model.get_image_features(pixel_values=pixel)
            if not isinstance(feats, torch.Tensor):  # newer transformers return a model output
                feats = feats.pooler_output if getattr(feats, "pooler_output", None) is not None else feats[0]
        return feats[0].numpy()
    return encode, 512


def efficientnet_encoder():
    import torch
    from torchvision import models
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights).eval()
    model.classifier = torch.nn.Identity()
    tf = weights.transforms()

    def encode(img):
        with torch.no_grad():
            return model(tf(img).unsqueeze(0))[0].numpy()
    return encode, 1280


MEIBO_FEATURES = [
    "ridge_density_s2", "ridge_density_s4", "ridge_strength_s2", "ridge_strength_s4",
    "tophat_bright_fraction", "tophat_mean", "local_contrast_mean", "central_ridge_density_s2",
]


def meibo_texture(img: Image.Image) -> np.ndarray:
    """Whole-image proxies for bright tubular (gland-like) texture. Not a gland segmentation."""
    g = np.asarray(img.convert("L").resize((680, 512)), dtype=np.float32) / 255.0
    feats = {}
    for s in (2, 4):
        hxx = ndimage.gaussian_filter(g, s, order=(0, 2))
        hyy = ndimage.gaussian_filter(g, s, order=(2, 0))
        hxy = ndimage.gaussian_filter(g, s, order=(1, 1))
        tmp = np.sqrt((hxx - hyy) ** 2 + 4 * hxy ** 2)
        l2 = 0.5 * (hxx + hyy - tmp)  # most negative eigenvalue -> bright ridge
        ridge = np.clip(-l2, 0, None) * s ** 2
        thr = np.percentile(ridge, 90)
        feats[f"ridge_density_s{s}"] = float((ridge > max(thr, 1e-3)).mean())
        feats[f"ridge_strength_s{s}"] = float(ridge.mean())
        if s == 2:
            c = ridge[128:384, 170:510]
            feats["central_ridge_density_s2"] = float((c > max(thr, 1e-3)).mean())
    opened = ndimage.grey_opening(g, size=(15, 15))
    tophat = g - opened
    feats["tophat_bright_fraction"] = float((tophat > 0.05).mean())
    feats["tophat_mean"] = float(tophat.mean())
    local_mean = ndimage.uniform_filter(g, 31)
    local_sq = ndimage.uniform_filter(g ** 2, 31)
    feats["local_contrast_mean"] = float(np.sqrt(np.clip(local_sq - local_mean ** 2, 0, None)).mean())
    return np.array([feats[k] for k in MEIBO_FEATURES], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["dinov2_small", "clip_vit_b32", "efficientnet_b0", "meibo_texture"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    table = image_table()
    ids = table["participant_id"].to_numpy()
    print(f"{len(table)} participants x {len(SLOT_NAMES)} image slots")
    encoders = {"dinov2_small": dinov2_encoder, "clip_vit_b32": clip_encoder, "efficientnet_b0": efficientnet_encoder}
    for name in args.only:
        print(f"Embedding with {name} ...")
        if name == "meibo_texture":
            arr = np.stack([
                np.stack([meibo_texture(load_rgb(row["meibo_upper"])), meibo_texture(load_rgb(row["meibo_lower"]))])
                for _, row in table.iterrows()
            ])
            np.savez(OUT / f"{name}.npz", participant_id=ids, slots=np.array(SLOT_NAMES[:2]), X=arr,
                     feature_names=np.array(MEIBO_FEATURES))
        else:
            encode, dim = encoders[name]()
            arr = embed_all(table, encode, dim)
            np.savez(OUT / f"{name}.npz", participant_id=ids, slots=np.array(SLOT_NAMES), X=arr)
        print(f"  saved {name}: {arr.shape}")


if __name__ == "__main__":
    main()
