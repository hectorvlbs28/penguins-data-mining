import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import FEATURES, K_CLUSTERS, RANDOM_SEED, IMG_DPI

CLUSTER_COLORS = ["#9467BD", "#E377C2", "#17BECF"]


# Normaliza los datos antes de aplicar K-Means.La normalización es obligatoria aquí porque los atributos tienen escalas muy diferentes.
def entrenar(X: np.ndarray, k: int = K_CLUSTERS):
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)

    model = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    model.fit(X_norm)

    return model, scaler


# Cruza los clusters asignados con las especies reales para ver qué tan bien K-Means recuperó la estructura del dataset.
def interpretar(model: KMeans, df: pd.DataFrame):
    labels = model.labels_
    """
    print(f"\nTamaño de cada cluster:")
    for i, count in enumerate(np.bincount(labels)):
        print(f"  Cluster {i}: {count} instancias")
    """
    print("\nCorrespondencia clusters vs especies reales:")
    cross = pd.crosstab(
        pd.Series(labels, name="Cluster"),
        pd.Series(df["species"].values, name="Especie"),
    )
    print(cross)

    return labels, cross


# Panel comparativo: clases reales (izquierda) vs clusters K-Means (derecha), usando flipper_length y body_mass como ejes 2D porque son los atributos más discriminativos visualmente.
def plot_clusters(X: np.ndarray, labels: np.ndarray,
                  model: KMeans, scaler: StandardScaler,
                  df: pd.DataFrame, class_names: list,
                  output_path="fig10_kmeans.png"):
    from config import COLOR_LIST

    # Índices de los atributos a graficar
    xi = FEATURES.index("flipper_length_mm")
    yi = FEATURES.index("body_mass_g")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Clases reales
    for i, sp in enumerate(df["species"].unique()):
        mask = df["species"].values == sp
        axes[0].scatter(X[mask, xi], X[mask, yi],
                        label=sp, color=COLOR_LIST[i],
                        alpha=0.7, edgecolors="k", linewidths=0.3)
    axes[0].set_xlabel("Longitud de Aleta (mm)")
    axes[0].set_ylabel("Masa Corporal (g)")
    axes[0].set_title("Clases Reales", fontweight="bold")
    axes[0].legend()

    # Clusters K-Means
    for i in range(model.n_clusters):
        mask = labels == i
        axes[1].scatter(X[mask, xi], X[mask, yi],
                        label=f"Cluster {i}", color=CLUSTER_COLORS[i],
                        alpha=0.7, edgecolors="k", linewidths=0.3)

    # Centroides desescalados para graficarlos en el espacio original
    centers_orig = scaler.inverse_transform(model.cluster_centers_)
    axes[1].scatter(centers_orig[:, xi], centers_orig[:, yi],
                    c="black", marker="X", s=200,
                    label="Centroides", zorder=5)
    axes[1].set_xlabel("Longitud de Aleta (mm)")
    axes[1].set_ylabel("Masa Corporal (g)")
    axes[1].set_title(f"Clusters K-Means (k={model.n_clusters})",
                      fontweight="bold")
    axes[1].legend()

    plt.suptitle("K-Means vs Clases Reales — Palmer Penguins",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Método del codo: grafica la inercia (suma de distancias al centroide) para distintos valores de k.
def plot_elbow(X: np.ndarray, scaler: StandardScaler,
               output_path="fig11_elbow.png"):
    X_norm = scaler.transform(X)
    inertias = []
    ks = range(1, 8)

    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        km.fit(X_norm)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, inertias, "o-", color="#4C72B0", linewidth=2, markersize=8)
    ax.axvline(x=K_CLUSTERS, color="red", linestyle="--",
               alpha=0.7, label=f"k={K_CLUSTERS} seleccionado")
    ax.set_xlabel("Número de Clusters (k)")
    ax.set_ylabel("Inercia")
    ax.set_title("Método del Codo — Selección de k óptimo",
                 fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")
