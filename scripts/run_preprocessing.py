"""Data preparation: group-aware split, label-conflict exclusion and region
crops. Needs MediaPipe (the ``fatigue-prep`` environment).

Outputs
    outputs/splits/split.csv              one row per raw image
    outputs/splits/split_summary.csv      images and groups per class/split
    outputs/splits/leakage_check.csv      near-duplicate pairs across splits (0)
    outputs/splits/cross_label_identical.csv
    outputs/processed/<task>/<class>/<file>.jpg   224x224 crops
    outputs/processed/manifest.csv        split + crop status per image
    outputs/processed/crop_status.csv
    outputs/figures/crop_status.png, crop_examples.png
"""

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from fatigue.config import check_raw_data, ensure_output_dirs, load_config
from fatigue.data import cropping, figures, profiling, splitting

SPLIT_COLUMNS = ["task", "class", "filename", "group", "split", "excluded", "exclusion_reason"]


def _show(title: str, df) -> None:
    print(f"\n== {title} ==")
    print(df.to_string(index=False) if len(df) else "(none)")


def main() -> None:
    config = load_config()
    raw_data = check_raw_data(config)
    ensure_output_dirs(config)
    paths = {k: Path(v) for k, v in config["paths"].items()}
    task_classes = profiling.task_classes_from_config(config)
    split_cfg = config["split"]
    prep = config["preprocessing"]
    size = tuple(config["dataset"]["image_size"])
    max_distance = split_cfg["similarity_max_distance"]
    ratios = {"train": split_cfg["train_ratio"], "val": split_cfg["val_ratio"], "test": split_cfg["test_ratio"]}

    # ---- 1. Split -------------------------------------------------------
    print("Profiling raw images (dHash) ...")
    images = profiling.profile_images(raw_data, task_classes)
    split = splitting.split_images(images, max_distance, ratios, split_cfg["seed"])
    summary = splitting.split_summary(split)
    leak = splitting.leakage_check(split, max_distance)
    conflicts = splitting.cross_label_identical(images)

    split[SPLIT_COLUMNS].to_csv(paths["splits"] / "split.csv", index=False)
    summary.to_csv(paths["splits"] / "split_summary.csv", index=False)
    leak.to_csv(paths["splits"] / "leakage_check.csv", index=False)
    conflicts.to_csv(paths["splits"] / "cross_label_identical.csv", index=False)

    _show("Split summary", summary)
    _show("Leakage check (must be 0 across splits)", leak)
    if (leak["pairs_across_splits"] > 0).any():
        raise RuntimeError("Near-duplicate pairs straddle two splits; the grouping is broken.")

    # ---- 2. Crop --------------------------------------------------------
    kept = split[~split["excluded"]].reset_index(drop=True)
    detector = cropping.LandmarkDetector(paths["models"] / prep["landmarker_model"],
                                         prep["min_detection_confidence"])
    rows = []
    try:
        for row in tqdm(kept.to_dict("records"), desc="Cropping"):
            policy = prep["tasks"][row["task"]]
            src = raw_data / row["class"] / row["filename"]
            dst = paths["processed"] / row["task"] / row["class"] / row["filename"]
            result = cropping.process_image(src, dst, policy["region"], detector, size,
                                            prep["margin_ratio"], policy["min_bbox_area_ratio"],
                                            policy["fallback"])
            rows.append(result)
    finally:
        detector.close()

    # Images the crop policy dropped join the excluded set, with the crop
    # status as the reason; the manifest is the final word on what is usable.
    manifest = kept[SPLIT_COLUMNS].copy()
    for key in ("status", "box_area_ratio", "box", "saved"):
        manifest[key] = [r[key] for r in rows]
    dropped = ~manifest["saved"]
    manifest.loc[dropped, "excluded"] = True
    manifest.loc[dropped, "exclusion_reason"] = manifest.loc[dropped, "status"]
    manifest.loc[dropped, "split"] = ""
    manifest["path"] = [str(Path(t) / c / f) if s else ""
                        for t, c, f, s in zip(manifest["task"], manifest["class"], manifest["filename"], manifest["saved"])]
    manifest = pd.concat([manifest, split[split["excluded"]][SPLIT_COLUMNS]], ignore_index=True)
    manifest["saved"] = manifest["saved"].fillna(False).astype(bool)
    manifest.to_csv(paths["processed"] / "manifest.csv", index=False)

    status = (manifest[manifest["status"].notna()]
              .groupby(["task", "class", "status"]).size().rename("n_images").reset_index())
    status["share"] = status["n_images"] / status.groupby(["task", "class"])["n_images"].transform("sum")
    status.to_csv(paths["processed"] / "crop_status.csv", index=False)
    _show("Crop status", status)

    final = splitting.split_summary(manifest)
    final.to_csv(paths["processed"] / "manifest_summary.csv", index=False)
    _show("Usable images per split (after crop exclusions)", final)
    _show("Exclusions by reason", manifest[manifest["excluded"]]
          .groupby(["task", "exclusion_reason"]).size().rename("n_images").reset_index())

    figures.plot_crop_status(status, paths["figures"] / "crop_status.png")
    figures.crop_examples(paths["processed"], manifest[manifest["saved"]],
                          paths["figures"] / "crop_examples.png", seed=split_cfg["seed"])

    print(f"\nSplit tables saved to {paths['splits']}")
    print(f"Crops and manifest saved to {paths['processed']}")
    print(f"Figures saved to {paths['figures']}")


if __name__ == "__main__":
    main()
