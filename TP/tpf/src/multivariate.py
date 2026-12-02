"""Análisis adicional multivariado: PCA por etapa.

Componentes principales de la matriz de correlación de las variables estandarizadas dentro de
cada registro y canal, para que pesen las diferencias entre etapas y no la amplitud propia de
cada persona o canal.

La detección de outliers multivariados (distancia de Mahalanobis + Tukey) es parte del pipeline
y está en quality.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

LOG_VARIABLES = ("delta_abs", "total_power")
PCA_VARIABLES = ["total_power", "delta_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "sample_entropy"]


def _clean(obs: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Épocas sin artefactos de las 5 etapas, con las potencias en log10."""
    data = obs[~obs["is_artifact"] & obs["stage_code"].isin(config.SCORED_STAGES)].copy()
    for column in LOG_VARIABLES:
        if column in columns:
            data[column] = np.log10(data[column])
    return data


def pca_by_stage(obs: pd.DataFrame, columns: list[str] = PCA_VARIABLES) -> dict[str, pd.DataFrame]:
    """PCA de la matriz de correlación, con las variables estandarizadas por registro y canal.

    Devuelve `scores` (PC1 y PC2 de cada época, con su etapa), `variance` (autovalor y varianza
    explicada por componente) y `loadings` (correlación entre cada variable y cada componente).
    El signo de cada componente se fija para que su variable de mayor peso sea positiva.
    """
    data = _clean(obs, columns)
    values = data[columns]
    groups = values.groupby([data["recording_id"], data["channel"]], observed=True)
    z = ((values - groups.transform("mean")) / groups.transform("std")).dropna()

    eigenvalues, eigenvectors = np.linalg.eigh(np.corrcoef(z.to_numpy(), rowvar=False))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    eigenvectors *= np.sign(eigenvectors[np.abs(eigenvectors).argmax(axis=0), range(len(columns))])
    names = [f"PC{i + 1}" for i in range(len(columns))]

    standardized = (z - z.mean()) / z.std()
    scores = pd.DataFrame(standardized.to_numpy() @ eigenvectors[:, :2], columns=["PC1", "PC2"], index=z.index)
    scores["stage_code"] = data.loc[z.index, "stage_code"]
    explained = eigenvalues / eigenvalues.sum()
    return {
        "scores": scores,
        "variance": pd.DataFrame({"autovalor": eigenvalues, "varianza explicada": explained,
                                  "varianza acumulada": np.cumsum(explained)}, index=names),
        "loadings": pd.DataFrame(eigenvectors * np.sqrt(eigenvalues), index=columns, columns=names),
    }
