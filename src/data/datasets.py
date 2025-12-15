import os, glob, random
import torch
from torch.utils.data import Dataset
import cv2

def list_videos(root):
    videos = []
    for label, cls in enumerate(["real", "fake"]):
        cls_dir = os.path.join(root, cls)
        for vid in sorted(os.listdir(cls_dir)):
            vdir = os.path.join(cls_dir, vid)
            if os.path.isdir(vdir):
                videos.append((vdir, label, f"{cls}_{vid}"))
    return videos

def split_videos_stratified(videos, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    rng = random.Random(seed)

    reals = [v for v in videos if v[1] == 0]
    fakes = [v for v in videos if v[1] == 1]
    rng.shuffle(reals)
    rng.shuffle(fakes)

    def split_one(lst):
        n = len(lst)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train = lst[:n_train]
        val = lst[n_train:n_train+n_val]
        test = lst[n_train+n_val:]
        return train, val, test

    r_tr, r_va, r_te = split_one(reals)
    f_tr, f_va, f_te = split_one(fakes)

    train = r_tr + f_tr
    val   = r_va + f_va
    test  = r_te + f_te

    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test

class SplitFrameDataset(Dataset):
    def __init__(self, video_list, image_size=224, max_frames_per_video=None):
        self.samples = []
        self.image_size = image_size
        for vdir, label, video_id in video_list:
            frames = sorted(glob.glob(os.path.join(vdir, "*.jpg")))
            if max_frames_per_video is not None:
                frames = frames[:max_frames_per_video]
            for f in frames:
                self.samples.append((f, label, video_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = cv2.imread(path)
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = torch.tensor(img).permute(2,0,1).float() / 255.0
        return img, torch.tensor(label), video_id
