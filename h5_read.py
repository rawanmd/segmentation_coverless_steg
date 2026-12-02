import h5py
import numpy as np

NUMBER_OF_FILES_TO_READ = 5 # sets the number of files read from the 500 images in generated h5 files

with h5py.File("dataset/SAM_outputs_clean.h5", "r") as h5:
    for key in sorted(h5.keys())[:NUMBER_OF_FILES_TO_READ]:  # remove [:5] to run on all 500 images
        image = h5[key]
        if image.attrs["mask_count"] == 0:
            continue

        masks = image["segmentation"][:]
        boxes = image["bbox"][:]
        areas = image["area"][:]
        iou = image["predicted_iou"][:]
        stability = image["stability_score"][:]

        print(f"[{key}] Filename:", image.attrs["filename"])
        print(f"[{key}] Number of masks:", image.attrs["mask_count"])
        print(f"[{key}] Mask shape:", masks.shape)