import os
import shutil
import random
from tqdm import tqdm

# Splits folder into train/val/test
# chest_xray/
#     NORMAL/
#     PNEUMONIA/

def split_dataset(base_dir="chest_xray", output_dir="chest_xray_split", train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    classes = ["NORMAL", "PNEUMONIA"]

    # Create output folders
    for split in ["train", "val", "test"]:
        for cls in classes:
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

    for cls in classes:
        cls_folder = os.path.join(base_dir, cls)
        images = os.listdir(cls_folder)
        random.shuffle(images)

        total = len(images)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:]
        }

        for split, files in splits.items():
            for f in tqdm(files, desc=f"Copying {cls} -> {split}"):
                src = os.path.join(cls_folder, f)
                dst = os.path.join(output_dir, split, cls, f)
                shutil.copy(src, dst)

    print("Dataset successfully split and saved to:", output_dir)


if __name__ == "__main__":
    split_dataset()
