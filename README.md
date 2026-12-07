# Spatial-Survival-RSF

This repository contains code examples and figures from "Where Will They Drill? Random Survival Forests for Spatially Dependent Event Prediction" paper.

<p align="center">
  <img src="example_data/workflow1_numbered.png" alt="Proposed workflow for spatiotemporal drilling activity prediction" width="750">
</p>

The analysis was developed against a commercial well and production database that
cannot be redistributed, so this repository ships a generator for a synthetic
dataset with the same structure. The notebook runs on that dataset unchanged.

## Requirements

Python 3.11 with:

| Package | Version used |
| --- | --- |
| pandas | 2.3.3 |
| numpy | 2.4.1 |
| geopandas | 1.1.2 |
| shapely | 2.1.2 |
| scipy | 1.16.3 |
| scikit-learn | 1.8.0 |
| scikit-survival | 0.27.0 |
| matplotlib | 3.10.8 |
| contextily | 1.7.0 |

`scikit-survival` and `geopandas` are easiest to install through conda:

```bash
conda create -n drilling python=3.11
conda activate drilling
conda install -c conda-forge geopandas scikit-survival matplotlib scipy scikit-learn contextily
```

## Running

The repository already includes a generated dataset in `example_data/`, so the
notebook can be opened and run directly:

```bash
jupyter lab spatial-rsf-combined.ipynb
```

To regenerate the dataset, optionally with a different seed:

```bash
python make_example_data.py --outdir example_data --seed 42
```

`contextily` downloads basemap tiles for two of the map figures, so those cells
need an internet connection. Everything else runs offline.

A full pass takes roughly 20 minutes, most of it in the permutation-importance
and radius-sweep sections.

## Contents

| Path | Description |
| --- | --- |
| `spatial-rsf-combined.ipynb` | Full workflow: grid construction, feature engineering, variogram analysis, the survival model, and the neighbourhood-radius ablation |
| `make_example_data.py` | Generates the synthetic dataset |
| `example_data/` | Generated wells, production, rigs, trend areas, permits and settlements |

## Notes on the synthetic data

The values are not derived from the commercial records. The field is a plain
400 x 140 km rectangle, and the distributions are analytic forms chosen so the
orders of magnitude are plausible for an onshore unconventional play.

What is reproduced is the spatiotemporal structure rather than the values.
Drilling starts from a handful of cores, spreads outward year by year, and
infills behind the front, so distance to the drilling front, angular coverage
and cumulative well count carry signal. Concordance indices from the synthetic
data run higher than those reported in the paper, because a simulated drilling
programme follows its own attractiveness surface more faithfully than operators
follow theirs.
