"""
Assigns K-Means cluster ids (see README.md, "Resultado atual") to critical
points from a features CSV produced by extract_features.py.

This is NOT a re-clustering: the StandardScaler + KMeans are fit on the
--train-features CSV (by default the original exercise_features.csv, the
same data CLUSTERING_CERTO.ipynb was validated against - same filtering,
same 23-feature "all" set, same K=4/n_init=10/random_state=42 as cell 12
of the notebook) and then just used to .transform()/.predict() whatever
--input CSV you give it. This keeps cluster ids meaning the same thing
(same centroids) for new data as for the ones the README describes - a
fresh fit on only the new rows would produce a different, unrelated
partition with no guarantee cluster 0 there means the same thing as
cluster 0 in the README.

Rows excluded by the notebook's own filter (pass moves, or either side's
nearest stone distance <= 0 - no real board context) are kept in the
output with an empty cluster_kmeans, not dropped - every (correlationId,
criticalPointIndex) from --input gets a row, so --output can be joined
straight into a seed-building step without a second filtering pass.

Usage:
    python3 assign_clusters.py \\
        --train-features csvs/exercise_features.csv \\
        --input csvs/exercise_features_v2.csv \\
        --output results/exercise_clusters_v2.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

IDENTIFIER_COLUMNS = ["correlationId", "criticalPointIndex", "move", "phase", "winrateDrop"]

STRUCTURAL_FEATURES = ["candidate_count", "mean_depth", "max_depth", "depth_std"]
DECISION_FEATURES = ["visit_entropy", "utility_gap", "prior_visit_gap"]
SPATIAL_FEATURES = ["spatial_dispersion", "mean_move_distance", "pv_overlap"]
POSITIONAL_FEATURES = [
    "own_stone_density", "opponent_stone_density",
    "nearest_own_stone", "nearest_opponent_stone", "edge_distance",
]
GROUP_FEATURES = [
    "nearest_own_group_liberties", "nearest_own_group_size",
    "nearest_opponent_group_liberties", "nearest_opponent_group_size",
    "local_group_count", "weakest_own_group_distance", "weakest_opponent_group_distance",
    "local_own_group_min_liberties", "local_opponent_group_min_liberties",
]

# Same "all" experiment as the notebook: edge_distance dropped (~0 significance, B.8).
FEATURE_COLUMNS = (
    STRUCTURAL_FEATURES + DECISION_FEATURES + SPATIAL_FEATURES
    + [f for f in POSITIONAL_FEATURES if f != "edge_distance"]
    + GROUP_FEATURES
)

K = 4
RANDOM_STATE = 42


def readFiltered(csvPath: Path) -> pd.DataFrame:
    frame = pd.read_csv(csvPath, dtype={"correlationId": str})
    keep = (
        (frame["move"].str.lower() != "pass")
        & (frame["nearest_own_stone"] > 0)
        & (frame["nearest_opponent_stone"] > 0)
    )
    return frame, keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-features", type=Path, default=Path("csvs/exercise_features.csv"),
                         help="Features CSV to fit the scaler/KMeans on (default: the original, already-validated dataset).")
    parser.add_argument("--input", required=True, type=Path, help="Features CSV to assign cluster ids to.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    trainFrame, trainKeep = readFiltered(args.train_features)
    trainX = trainFrame.loc[trainKeep, FEATURE_COLUMNS].to_numpy()

    scaler = StandardScaler()
    trainXScaled = scaler.fit_transform(trainX)

    kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
    kmeans.fit(trainXScaled)

    print(f"Trained on {len(trainFrame)} rows from {args.train_features} "
          f"({trainKeep.sum()} kept after filtering). Cluster sizes: "
          f"{np.bincount(kmeans.labels_).tolist()}")

    inputFrame, inputKeep = readFiltered(args.input)

    clusterColumn = pd.array([pd.NA] * len(inputFrame), dtype="Int64")
    if inputKeep.any():
        inputX = inputFrame.loc[inputKeep, FEATURE_COLUMNS].to_numpy()
        inputXScaled = scaler.transform(inputX)
        clusterColumn[inputKeep.to_numpy()] = kmeans.predict(inputXScaled)

    outputFrame = inputFrame[IDENTIFIER_COLUMNS].copy()
    outputFrame["cluster_kmeans"] = clusterColumn

    args.output.parent.mkdir(parents=True, exist_ok=True)
    outputFrame.to_csv(args.output, index=False)

    assigned = outputFrame["cluster_kmeans"].notna().sum()
    print(f"{len(outputFrame)} rows written to {args.output} "
          f"({assigned} assigned a cluster, {len(outputFrame) - assigned} left empty - filtered out by the same rule as training).")
    if assigned:
        print(f"Cluster sizes in {args.input}: "
              f"{outputFrame['cluster_kmeans'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
