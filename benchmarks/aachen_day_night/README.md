# Aachen Day-Night v1.1: PosA localization evaluation

This directory prepares a standard HLoc-style **Aachen Day-Night v1.1**
localization submission for a trained PosA checkpoint. It is independent of
training and existing MegaDepth benchmarks.

The pipeline:

1. extracts PosA sparse keypoints and descriptors for all database/query images;
2. uses the official reference SfM model's covisibility to match database images
   with PosA Dual-Softmax and re-triangulate an PosA 3D model;
3. uses HLoc NetVLAD top-50 retrieval by default to pair each query with database images;
4. matches those pairs with the same PosA Dual-Softmax rule;
5. uses HLoc/PyCOLMAP PnP+RANSAC to write a benchmark submission pose file.

The public v1.1 dataset contains 6,697 reference images and 1,015 queries.
Query ground truth is **private**, so there is no valid local final recall score.
The final result must be submitted to the [Visual Localization Benchmark
submission page](https://www.visuallocalization.net/submission/), which returns
the standard `(0.25 m, 2 deg)`, `(0.5 m, 5 deg)`, and `(5 m, 10 deg)` scores.

## Prerequisites

Use the same environment as PosA and install the project requirements, including
HLoc and PyCOLMAP:

```bash
pip install -r requirements.txt
python -c "import hloc, pycolmap; print('HLoc and PyCOLMAP are available')"
```

The first NetVLAD retrieval run downloads its pretrained global-descriptor
weights through HLoc. For an offline cluster, populate the HLoc/Torch cache
before launching the full pipeline.

## Dataset download

The official v1.1 source is the [Aachen Day-Night data
server](https://data.ciirc.cvut.cz/public/projects/2020VisualLocalization/Aachen-Day-Night/).
The required archives total about 6.4 GB before extraction. Do not download
`aachen.db` (about 19 GB): this pipeline does not use it.

```bash
bash benchmarks/aachen_day_night/download_aachen_v1_1.sh datasets/aachen_v1.1
```

The expected layout is:

```text
datasets/aachen_v1.1/
  images_upright/db/...
  images_upright/query/...
  3D-models/aachen_v_1_1/
  queries/day_time_queries_with_intrinsics.txt
  queries/*_time_queries_with_intrinsics.txt
```

The v1.1 archive contains the 191-image Night query list.  The downloader also
fetches the public 824-image Day query list from the official server.  The
pipeline discovers every `*_time_queries_with_intrinsics.txt` file in
`queries/`; when both files are present, it localizes all 1,015 official
queries and the benchmark submission reports separate Day and Night scores.
If the Day list is missing from an already extracted dataset, download it with:

```bash
curl -L --fail \
  https://data.ciirc.cvut.cz/public/projects/2020VisualLocalization/Aachen-Day-Night/queries/day_time_queries_with_intrinsics.txt \
  -o datasets/aachen_v1.1/queries/day_time_queries_with_intrinsics.txt
```

## Run PosA

Run from the repository root. Pass `--config` whenever the checkpoint does not
contain its `hyper_parameters.model_config` or when you want to make the
architecture explicit.

```bash
python -m benchmarks.aachen_day_night.pipeline_posa \
  --dataset-root datasets/aachen_v1.1 \
  --weights checkpoints/rdd_best.ckpt \
  --config configs/descriptor_o_no_orphan.yaml \
  --outputs results/aachen_day_night/rdd_best \
  --run-name rdd_best \
  --device cuda \
  --resize 1600 \
  --max-keypoints 4096 \
  --match-threshold 0.01 \
  --num-covis 20 \
  --num-loc 50 \
  --pnp-ransac-threshold 12
```

The first full run is expensive: PosA must extract features for about 7,700
images and match database covisibility pairs to build its own 3D model. HDF5
features and matches are retained in `--outputs`, so an interrupted run can be
resumed. A complete reference model is also reused automatically; pass
`--rebuild-reference` only when changing the reference features or matches.
Use the same `resize`, `max-keypoints`, matching threshold, retrieval
count, PnP threshold, and dataset version for every compared method.

If the final COLMAP global bundle adjustment raises `MemoryError: bad
allocation`, use `--triangulation-mode low-memory`.  It preserves the known
reference camera poses and triangulates PosA tracks but skips only the final
global BA/retriangulation cycle.  It is a practical fallback for a local
machine, not a replacement for the default `full` mode when reporting
paper-comparable results; run the default full mode on a high-memory node.

## Outputs and official evaluation

The final pose file has the form:

```text
results/aachen_day_night/rdd_best/Aachen-v1.1_rdd_best_netvlad50.txt
```

Upload this exact text file to the [Visual Localization Benchmark submission
page](https://www.visuallocalization.net/submission/). The pipeline also writes
`<run-name>_run_manifest.json`, local HDF5 features/matches, retrieval pairs,
and localization logs for reproducibility.

## Advanced: fixed retrieval pairs

To compare only local features while holding retrieval fixed, pass a precomputed
HLoc query-database pairs file:

```bash
python -m benchmarks.aachen_day_night.pipeline_posa ... \
  --retrieval-pairs /path/to/pairs-query-netvlad50.txt
```

Then no NetVLAD extraction is performed. The file must contain lines of the
form `query/name.jpg database/name.jpg`, with names relative to
`images_upright/`.
