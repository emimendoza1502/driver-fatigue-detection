"""Second CRISP-DM iteration: ablations on the mouth task and Grad-CAM.

1. Split strictness: re-split the same crops (random by frame, similarity
   groups at several thresholds), retrain one seed, evaluate each on its
   own test split, and measure how close test images are to training.
2. Input: train on resized full frames under the first-iteration split.
3. Grad-CAM on first-iteration models and on the full-frame model.

Writes ``iteration2_results.csv`` to ``outputs/results`` and
``split_ablation.png`` / ``gradcam.png`` to ``outputs/figures``. Models and
histories carry a label so nothing from the first iteration is overwritten.
Needs TensorFlow.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fatigue.config import check_raw_data, ensure_output_dirs, load_config
from fatigue.data import profiling
from fatigue.evaluation import ablation, evaluate, gradcam, plots
from fatigue.models import data, train


def evaluate_variant(model_path: Path, frame: pd.DataFrame, root: Path, image_size, batch_size,
                     boot_seed: int) -> dict:
    probs = evaluate.predict_frame(model_path, frame, root, image_size, batch_size)
    scored = frame.assign(prob=probs)
    row = evaluate.frame_metrics(scored["label"].to_numpy(), probs)
    row.update(evaluate.group_bootstrap(scored, n_boot=1000, seed=boot_seed))
    return row


def main() -> None:
    config = load_config()
    raw_data = check_raw_data(config)
    ensure_output_dirs(config)
    paths = {k: Path(v) for k, v in config["paths"].items()}
    it2 = config["iteration2"]
    task, seed = it2["task"], it2["seed"]
    image_size = tuple(config["dataset"]["image_size"])
    batch_size = config["training"]["batch_size"]
    positive = config["dataset"]["positive_class"][task]
    split_cfg = config["split"]
    ratios = {"train": split_cfg["train_ratio"], "val": split_cfg["val_ratio"], "test": split_cfg["test_ratio"]}

    manifest = pd.read_csv(paths["processed"] / data.MANIFEST_NAME)
    print("Profiling raw images (dHash) ...")
    images = profiling.profile_images(raw_data, profiling.task_classes_from_config(config))

    rows = []

    # ---- 1. Split strictness ------------------------------------------
    for threshold in it2["split_thresholds"]:
        name = ablation.variant_name(threshold)
        print(f"\n==== split variant: {name} ====")
        variant = ablation.split_variant(images, manifest, task, threshold, ratios, split_cfg["seed"])
        distances = ablation.nearest_train_distance(variant, images)
        result = train.train_task(task, seed, config, variant, paths["processed"], paths["models"],
                                  paths["results"], epochs=it2["epochs"],
                                  fine_tune_epochs=it2["fine_tune_epochs"], verbose=0,
                                  label=f"split_{name}")
        test = data.task_frame(variant, task, "test", positive)
        row = {"experiment": "split", "variant": name, "input": "mouth_crop",
               "n_train": result["train_images"], "val_accuracy": result["val_accuracy"],
               "val_loss": result["val_loss"]}
        row.update(evaluate_variant(Path(result["model_path"]), test, paths["processed"], image_size,
                                    batch_size, split_cfg["seed"]))
        row.update(ablation.distance_summary(distances))
        rows.append(row)
        print(f"test accuracy {row['accuracy']:.3f} [{row['accuracy_ci_low']:.3f}, {row['accuracy_ci_high']:.3f}], "
              f"AUC {row['auc']:.3f}, groups {row['n_groups']}, nearest-train median {row['nearest_train_median']:.0f}")

    # ---- 2. Full frame under the first-iteration split ----------------
    print("\n==== input variant: full frame ====")
    full = ablation.full_frame_manifest(manifest, task)
    written = ablation.resize_full_frames(raw_data, paths["processed_fullframe"], full, image_size)
    print(f"{written} full frames resized to {paths['processed_fullframe']}")
    result = train.train_task(task, seed, config, full, paths["processed_fullframe"], paths["models"],
                              paths["results"], epochs=it2["epochs"], fine_tune_epochs=it2["fine_tune_epochs"],
                              verbose=0, label="fullframe")
    test_full = data.task_frame(full, task, "test", positive)
    main_variant = ablation.variant_name(split_cfg["similarity_max_distance"])
    baseline = next((r for r in rows if r["variant"] == main_variant), None)
    if baseline is None:
        raise ValueError(f"iteration2.split_thresholds must include the main split threshold "
                         f"({split_cfg['similarity_max_distance']}) so the full-frame run has a baseline")
    row = {"experiment": "input", "variant": baseline["variant"], "input": "full_frame",
           "n_train": result["train_images"], "val_accuracy": result["val_accuracy"], "val_loss": result["val_loss"]}
    row.update(evaluate_variant(Path(result["model_path"]), test_full, paths["processed_fullframe"], image_size,
                                batch_size, split_cfg["seed"]))
    row.update({k: baseline[k] for k in baseline if k.startswith("nearest_train") or k.startswith("share_within")})
    rows.append(row)
    print(f"test accuracy {row['accuracy']:.3f} [{row['accuracy_ci_low']:.3f}, {row['accuracy_ci_high']:.3f}], "
          f"AUC {row['auc']:.3f}")

    results = pd.DataFrame(rows)
    results.to_csv(paths["results"] / "iteration2_results.csv", index=False)
    show = ["experiment", "variant", "input", "n_train", "n", "n_groups", "accuracy", "accuracy_ci_low",
            "accuracy_ci_high", "auc", "fp", "fn", "nearest_train_median", "share_within_10"]
    print("\n== Iteration 2 results ==")
    print(results[show].to_string(index=False, float_format="{:.3f}".format))
    plots.plot_split_ablation(results, paths["figures"] / "split_ablation.png")

    # ---- 3. Grad-CAM ----------------------------------------------------
    gradcam_figure(config, paths, manifest, Path(result["model_path"]))

    print(f"\nResults saved to {paths['results'] / 'iteration2_results.csv'}")
    print(f"Figures saved to {paths['figures']}")


def gradcam_figure(config: dict, paths: dict, manifest: pd.DataFrame, full_frame_model: Path) -> None:
    """Grad-CAM on test images: first-iteration models per task, plus the
    full-frame model on the same mouth frames."""
    import keras

    print("\nGrad-CAM ...")
    it2 = config["iteration2"]
    task, seed, n = it2["task"], it2["seed"], it2["gradcam_examples"]
    usable = manifest[~manifest["excluded"].astype(bool)]
    panels = []
    for t, positive in config["dataset"]["positive_class"].items():
        frame = data.task_frame(usable, t, "test", positive)
        chosen = pd.concat([g.sample(n // 2, random_state=seed) for _, g in frame.groupby("class")])
        sample = frame[frame["filename"].isin(chosen["filename"])].head(n)
        cam = gradcam.GradCAM(keras.saving.load_model(paths["models"] / f"{train.run_name(t, seed)}.keras"))
        items = []
        for record in sample.to_dict("records"):
            image = np.asarray(Image.open(paths["processed"] / record["path"]).convert("RGB"))
            heat, prob = cam(image)
            items.append((gradcam.overlay(image, heat), f"{record['class']}  p={prob:.2f}"))
        panels.append((f"{t}\n(crop)", items))
        if t == task:
            cam_full = gradcam.GradCAM(keras.saving.load_model(full_frame_model))
            items = []
            for record in sample.to_dict("records"):
                path = paths["processed_fullframe"] / t / record["class"] / record["filename"]
                image = np.asarray(Image.open(path).convert("RGB"))
                heat, prob = cam_full(image)
                items.append((gradcam.overlay(image, heat), f"{record['class']}  p={prob:.2f}"))
            panels.append((f"{t}\n(full frame)", items))
    plots.plot_gradcam_grid(panels, paths["figures"] / "gradcam.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gradcam-only", action="store_true",
                        help="redraw gradcam.png from the saved models without retraining anything")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.gradcam_only:
        cfg = load_config()
        ps = {k: Path(v) for k, v in cfg["paths"].items()}
        man = pd.read_csv(ps["processed"] / data.MANIFEST_NAME)
        it2 = cfg["iteration2"]
        full_model = ps["models"] / f"{train.run_name(it2['task'], it2['seed'], 'fullframe')}.keras"
        if not full_model.exists():
            raise FileNotFoundError(f"{full_model} not found; run the full script first")
        gradcam_figure(cfg, ps, man, full_model)
    else:
        main()
