import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from collections import defaultdict

from src.utils import load_config
from src.models.convnext import ConvNeXtBinary
from src.data.datasets import list_videos, split_videos_stratified, SplitFrameDataset
from src.metrics import auc_roc, eer

def eval_video_level(model, dl):
    model.eval()
    per_vid_probs = defaultdict(list)
    per_vid_label = {}

    with torch.no_grad():
        for imgs, labels, vids in dl:
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            labels = labels.numpy()
            for p, y, v in zip(probs, labels, vids):
                per_vid_probs[v].append(float(p))
                per_vid_label[v] = int(y)

    y_true, y_score = [], []
    for v, probs in per_vid_probs.items():
        y_true.append(per_vid_label[v])
        y_score.append(float(np.mean(probs)))

    return auc_roc(y_true, y_score), eer(y_true, y_score), len(per_vid_probs)

def main():
    cfg = load_config("configs/base.yaml")
    root = os.path.join(cfg["data"]["root"], cfg["data"]["dataset"])  # ./data/ffpp

    videos = list_videos(root)
    train_v, val_v, test_v = split_videos_stratified(
        videos,
        train_ratio=cfg["data"]["train_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        test_ratio=cfg["data"]["test_ratio"],
        seed=cfg["seed"]
    )

    test_ds = SplitFrameDataset(test_v, image_size=cfg["data"]["image_size"])
    test_dl = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    model = ConvNeXtBinary()
    ckpt_path = "results/checkpoints/best.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))

    auc, e, n_vids = eval_video_level(model, test_dl)
    print(f"Loaded: {ckpt_path}")
    print(f"TEST videos: {n_vids}")
    print(f"TEST AUC: {auc}")
    print(f"TEST EER: {e}")

if __name__ == "__main__":
    main()
