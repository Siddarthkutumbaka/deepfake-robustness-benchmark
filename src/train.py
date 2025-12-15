import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils import load_config, seed_everything
from src.models.convnext import ConvNeXtBinary
from src.data.datasets import list_videos, split_videos_stratified, SplitFrameDataset
from src.metrics import auc_roc, eer

def eval_video_level(model, dl):
    model.eval()
    from collections import defaultdict
    import numpy as np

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

    y_true = np.array(y_true)
    y_score = np.array(y_score)
    return auc_roc(y_true, y_score), eer(y_true, y_score)

def main():
    cfg = load_config("configs/base.yaml")
    seed_everything(cfg["seed"])

    # paths
    root = os.path.join(cfg["data"]["root"], cfg["data"]["dataset"])  # ./data/ffpp
    os.makedirs("results/checkpoints", exist_ok=True)

    # split by video
    videos = list_videos(root)
    train_v, val_v, test_v = split_videos_stratified(
        videos,
        train_ratio=cfg["data"]["train_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        test_ratio=cfg["data"]["test_ratio"],
        seed=cfg["seed"]
    )

    train_ds = SplitFrameDataset(train_v, image_size=cfg["data"]["image_size"], max_frames_per_video=None)
    val_ds   = SplitFrameDataset(val_v,   image_size=cfg["data"]["image_size"], max_frames_per_video=None)

    train_dl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=0)
    val_dl   = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

    model = ConvNeXtBinary()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        for imgs, labels, _vid in train_dl:
            logits = model(imgs)
            loss = loss_fn(logits, labels.float())
            opt.zero_grad()
            loss.backward()
            opt.step()

        # val metrics (video-level)
        if len(val_ds) > 0:
            val_auc, val_eer = eval_video_level(model, val_dl)
            print(f"epoch={epoch+1}  val_auc={val_auc:.4f}  val_eer={val_eer:.4f}")
            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(model.state_dict(), "results/checkpoints/best.pt")
                print("saved results/checkpoints/best.pt")
        else:
            print("Val split empty (too few videos). Add more dummy videos or reduce val_ratio.")

if __name__ == "__main__":
    main()
