import numpy as np
import torch
from collections import defaultdict
from torch.utils.data import DataLoader

from src.data.datasets import FrameDataset
from src.models.convnext import ConvNeXtBinary
from src.metrics import auc_roc, eer

def aggregate(probs, method="mean"):
    probs = np.asarray(probs, dtype=np.float32)
    return float(np.median(probs)) if method == "median" else float(np.mean(probs))

def main():
    ds = FrameDataset("data/ffpp")
    dl = DataLoader(ds, batch_size=8, shuffle=False)

    model = ConvNeXtBinary()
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
        y_score.append(aggregate(probs, method="mean"))

    y_true = np.array(y_true)
    y_score = np.array(y_score)

    print("Video-level AUC:", auc_roc(y_true, y_score))
    print("Video-level EER:", eer(y_true, y_score))

if __name__ == "__main__":
    main()
