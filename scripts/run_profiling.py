"""Profile the raw dataset. Tables go to ``outputs/results``, figures to
``outputs/figures``. Run after editing the paths in ``config.yaml``."""

from pathlib import Path

from fatigue.config import check_raw_data, ensure_output_dirs, load_config
from fatigue.data import figures, profiling


def _show(title: str, df) -> None:
    print(f"\n== {title} ==")
    print(df.to_string(index=False) if len(df) else "(none)")


def main() -> None:
    config = load_config()
    raw_data = check_raw_data(config)
    ensure_output_dirs(config)
    results = Path(config["paths"]["results"])
    figs = Path(config["paths"]["figures"])
    task_classes = profiling.task_classes_from_config(config)
    group_gap = config["split"]["group_gap"]
    max_distance = config["split"]["similarity_max_distance"]

    counts = profiling.count_images_per_class(raw_data, task_classes)
    _show("Class counts", counts)

    print("\nReading every image (size, md5, dHash) ...")
    images = profiling.profile_images(raw_data, task_classes)
    sizes = profiling.size_summary(images)
    dupes = profiling.exact_duplicates(images)
    distances = profiling.consecutive_distances(images)
    near = profiling.near_duplicate_summary(distances, max_distance)
    all_pairs = profiling.near_duplicate_pairs(images, max_distance)
    components = profiling.component_summary(images)
    blocks = profiling.filename_blocks(images, group_gap)
    block_stats = profiling.block_summary(blocks)
    sim_blocks = profiling.similarity_blocks(images, group_gap, max_distance)
    sim_block_stats = profiling.block_summary(sim_blocks)

    _show("Image sizes", sizes)
    n_groups = dupes["md5"].nunique() if len(dupes) else 0
    _show(f"Exact duplicates ({n_groups} groups)",
          dupes[["task", "class", "filename", "md5", "scope"]] if len(dupes) else dupes)
    _show(f"Near duplicates among consecutive files (dHash <= {max_distance})", near)
    _show(f"Near duplicates among all pairs within a task (dHash <= {max_distance})", all_pairs)
    _show("Connected components of look-alike images, by threshold", components)
    _show(f"Blocks by filename numbering only (group_gap = {group_gap})", block_stats)
    _show(f"Blocks by numbering gap > {group_gap} or dHash distance > {max_distance}", sim_block_stats)

    tables = {
        "class_counts.csv": counts,
        "image_profile.csv": images,
        "size_summary.csv": sizes,
        "exact_duplicates.csv": dupes,
        "consecutive_distances.csv": distances,
        "near_duplicate_summary.csv": near,
        "near_duplicate_pairs.csv": all_pairs,
        "component_summary.csv": components,
        "filename_blocks.csv": blocks,
        "filename_block_summary.csv": block_stats,
        "similarity_blocks.csv": sim_blocks,
        "similarity_block_summary.csv": sim_block_stats,
    }
    for name, df in tables.items():
        df.to_csv(results / name, index=False)

    figures.plot_class_counts(counts, figs / "class_counts.png")
    figures.plot_image_sizes(images, figs / "image_sizes.png")
    figures.plot_consecutive_distances(distances, figs / "consecutive_distances.png", max_distance)

    print(f"\nTables saved to {results}")
    print(f"Figures saved to {figs}")


if __name__ == "__main__":
    main()
