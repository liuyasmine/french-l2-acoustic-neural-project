from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main():
    input_path = Path(snakemake.input.npz)
    output_path = Path(snakemake.output.pca_npz)

    dim = int(snakemake.params.dim)
    random_state = int(snakemake.params.random_state)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(input_path, allow_pickle=True)

    X = data["X"]
    token_indices = data["token_indices"]
    layer = int(data["layer"])
    model_name = str(data["model_name"])

    if np.isnan(X).any():
        raise ValueError(
            f"Input {input_path} contains NaN values. "
            "Please check Whisper extraction before PCA."
        )

    # Standardise dimensions before PCA.
    # This gives each hidden dimension mean 0 and variance 1.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(
        n_components=dim,
        random_state=random_state
    )

    X_pca = pca.fit_transform(X_scaled).astype(np.float32)

    np.savez_compressed(
        output_path,
        X=X_pca,
        token_indices=token_indices,
        layer=layer,
        model_name=model_name,
        pca_dim=dim,
        explained_variance_ratio=pca.explained_variance_ratio_,
        explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum())
    )

    print(f"Saved Whisper layer {layer} PCA-{dim} to {output_path}")
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {X_pca.shape}")
    print(f"Explained variance sum: {pca.explained_variance_ratio_.sum():.4f}")


if __name__ == "__main__":
    main()