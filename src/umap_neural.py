from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
import umap


def main():
    input_path = Path(snakemake.input.npz)
    output_path = Path(snakemake.output.umap_npz)

    n_neighbors = int(snakemake.params.n_neighbors)
    min_dist = float(snakemake.params.min_dist)
    random_state = int(snakemake.params.random_state)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(input_path, allow_pickle=True)

    X = data["X"]
    token_indices = data["token_indices"]
    layer = int(data["layer"])
    model_name = str(data["model_name"])

    if np.isnan(X).any():
        raise ValueError(f"Input contains NaN values: {input_path}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
    )

    X_umap = reducer.fit_transform(X_scaled).astype(np.float32)

    np.savez_compressed(
        output_path,
        X=X_umap,
        token_indices=token_indices,
        layer=layer,
        model_name=model_name,
        method="umap",
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    )

    print(f"Saved UMAP-2 representation to {output_path}")
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {X_umap.shape}")


if __name__ == "__main__":
    main()