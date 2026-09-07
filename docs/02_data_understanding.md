# 2. Data understanding

Everything in this note is produced by `python scripts/run_profiling.py`.
Tables live in `outputs/results/`, figures in `outputs/figures/`. Numbers
below are from the run of 2026-09-07 on the raw dataset at
`D:/Dissertation_FatigueDetection/data/raw/train`.

## 2.1 What the data is

Four folders of JPEG images, forming two independent binary tasks:

| Task  | Class   | Images | Share |
|-------|---------|-------:|------:|
| eyes  | Closed  |    660 | 49.9% |
| eyes  | Open    |    663 | 50.1% |
| mouth | no_yawn |    725 | 50.1% |
| mouth | yawn    |    723 | 49.9% |

Figure: `class_counts.png`.

Both tasks are balanced to within three images, so no class weighting or
resampling is needed. Beyond that, the two tasks are different kinds of
data and have to be treated differently from here on.

## 2.2 Image sizes

| Class   | Distinct sizes | Width range | Height range | Median | Most common |
|---------|---------------:|------------:|-------------:|-------:|------------:|
| Closed  | 546 | 46 to 1625 | 46 to 1625 | 300 x 300 | 323x300 (0.9%) |
| Open    | 520 | 50 to 1514 | 40 to 1515 | 309 x 300 | 159x155 (1.8%) |
| no_yawn |   1 | 640        | 480        | 640 x 480 | 640x480 (100%) |
| yawn    |   1 | 640        | 480        | 640 x 480 | 640x480 (100%) |

Figure: `image_sizes.png`.

**Eyes.** Practically every image has its own size. The scatter shows two
populations: square crops at any scale (the diagonal), and images
normalised to a height of 300 px (the horizontal band). Many are tiny; a
quarter are under 150 px on a side. These are already crops of the eye
region, not full faces. Running a face-landmark detector on them is
expected to fail or to return a spurious tiny box. That is what the
`preprocessing.min_bbox_area_ratio` guard in `config.yaml` is for, and the
preparation phase must define what happens when detection fails on an eye
crop (most likely: use the image as it is).

**Mouth.** Every image is 640 x 480 RGB. These are full video frames
(YawDD is a video dataset), which brings the redundancy problem below.

## 2.3 Duplicates and near-duplicates

Exact duplicates (identical bytes): **none** in any class.

Perceptual near-duplicates were measured with a 64-bit difference hash
(dHash) and the Hamming distance between hashes. Two checks were run:
between consecutively numbered files, and between every pair of images in
a task.

### Consecutive files

| Class   | Pairs | Distance <= 6 | Share | Median distance |
|---------|------:|--------------:|------:|----------------:|
| Closed  |  659 |   1 |  0.2% | 27 |
| Open    |  662 |   0 |  0.0% | 28 |
| no_yawn |  724 | 542 | 74.9% |  3 |
| yawn    |  722 | 525 | 72.7% |  3 |

Figure: `consecutive_distances.png`.

The eye images are independent stills: a file and its numeric neighbour
are as different as two random images. The mouth images are video: three
out of four neighbours are near-identical frames.

### All pairs within a task (distance <= 6)

| Task  | Class A | Class B | Near-duplicate pairs | Identical hash pairs | Images involved |
|-------|---------|---------|---------------------:|---------------------:|----------------:|
| eyes  | Closed  | Closed  |    22 |   0 |   38 |
| eyes  | Closed  | Open    |     1 |   0 |    2 |
| eyes  | Open    | Open    |    20 |   1 |   39 |
| mouth | no_yawn | no_yawn |  2320 | 305 |  698 |
| mouth | no_yawn | yawn    |  1973 |  27 |  839 |
| mouth | yawn    | yawn    |  2219 | 365 |  690 |

Three findings for the mouth task:

1. **The effective dataset is much smaller than 1448 frames.** Within each
   class, more than 300 pairs have an identical hash and almost every image
   has a near-duplicate. A random train/test split would put copies of
   the same frame on both sides and report an inflated test score.
2. **The two classes share scenes.** Nearly two thousand no_yawn frames
   have a look-alike in yawn. This is expected: both classes are cut from
   the same clips of the same drivers, and dHash mostly encodes the head,
   seat and background rather than the mouth. It means a model that sees
   the full frame can classify by *who* is in it. The preparation phase
   must crop to the mouth region, and the split must keep a driver's frames
   from both classes on the same side.
3. **27 frames are perceptually identical across yawn and no_yawn.** These
   are most likely yawn-onset frames labelled inconsistently. They should be
   listed (`near_duplicate_pairs.csv` gives the counts; the preparation
   phase will export the file pairs) and excluded from the test set.

For the eye task the near-duplicate counts are small and, at a threshold
of 6, almost entirely within class. The one identical pair in Open should
be checked by eye. Otherwise the eye images can be treated as independent.

## 2.4 File numbering and grouping

The split in `config.yaml` is group-aware: frames of one clip must not be
separated. Without subject identifiers, groups have to be inferred. Two
candidate signals were tested.

**Filename numbering alone** (new block when the number jumps by more than
`group_gap = 5`):

| Class   | Range      | Missing numbers | Blocks | Largest block |
|---------|-----------:|----------------:|-------:|--------------:|
| Closed  | 0 to 725   |   66 |   1 | 660 (100%) |
| Open    | 1 to 725   |   62 |   1 | 663 (100%) |
| no_yawn | 1 to 2623  | 1898 | 102 |  24 (3%)   |
| yawn    | 1 to 726   |    3 |   1 | 723 (100%) |

This signal fails. Eye numbering carries no temporal information at all
(section 2.3), and the yawn class is numbered continuously across clips, so
numbering gaps find no clip boundaries there. Only no_yawn, which was
subsampled from a larger set, shows gaps.

**Perceptual similarity** (connected components of the graph that links two
images when their dHash distance is at most a threshold):

| Task  | Threshold | Components | Singletons | Median size | Largest | Largest share |
|-------|----------:|-----------:|-----------:|------------:|--------:|--------------:|
| eyes  |  4 | 1313 | 1303 | 1 |   2 |  0.2% |
| eyes  |  6 | 1280 | 1245 | 1 |   8 |  0.6% |
| eyes  |  8 | 1134 | 1065 | 1 |  67 |  5.1% |
| eyes  | 10 |  873 |  816 | 1 | 349 | 26.4% |
| mouth |  4 |  287 |  124 | 2 |  31 |  2.1% |
| mouth |  6 |  180 |   47 | 7 |  66 |  4.6% |
| mouth |  8 |  120 |   18 | 9 | 280 | 19.3% |
| mouth | 10 |   68 |    6 | 9 | 755 | 52.1% |

At the conventional threshold of 10 half of the mouth task collapses into
one component, which cannot be split. At 6 the mouth task falls into 180
components with a median of 7 frames and none larger than 5% of the task:
plausible clip fragments, and small enough for a 70/15/15 split. For the
eye task the components are singletons at any strict threshold, confirming
that the eye images need no grouping.

## 2.5 Decisions carried forward

- `split.similarity_max_distance` is set to **6** in `config.yaml`, and
  groups are the connected components of the similarity graph, computed
  across both classes of a task. Filename numbering is not used by the
  split; `group_gap` only feeds the numbering report in the profiling
  script.
- Both tasks are split by component. For the eye task the components are
  singletons at this threshold, so the split is effectively at image
  level; the mouth task is split by clip fragment.
- The preparation phase must (a) crop mouth frames to the mouth region so
  the model cannot rely on scene identity, (b) handle landmark detection
  failure on already-cropped eye images without discarding the image, and
  (c) export and exclude the 27 cross-label identical frames from
  evaluation.
- Reported test scores for the mouth task must be read against the number
  of independent groups, not frames: about 180 components across the whole
  task, of which the test split ends up with 44 (section 3.2). Results are
  averaged over the three seeds in `training.seeds` for that reason.

## 2.6 Limitations of this analysis

- dHash is a coarse 8 x 8 gradient fingerprint. On tiny eye crops it can
  match images that merely share structure, which is why the threshold
  matters so much for the eye task and why a threshold of 10 was rejected.
- Near-duplicate components approximate clips, not drivers. Two clips of
  the same driver in different lighting will land in different components,
  so some subject leakage can remain. Without subject identifiers in the
  redistributed dataset this cannot be fully removed, and it is a stated
  limitation of the project.
