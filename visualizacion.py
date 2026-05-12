import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import COLOR_LIST, SPECIES_COLORS, IMG_DPI

sns.set_theme(style="whitegrid", palette="deep")


# Gráfica de barras con el conteo de pingüinos por especie y al lado, el desglose de especies por isla.
def fig1_distribucion(df, output_path="fig1_distribucion.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel izquierdo: conteo total por especie
    counts = df["species"].value_counts()
    axes[0].bar(counts.index, counts.values,
                color=COLOR_LIST[:len(counts)],
                edgecolor="white", linewidth=1.2)
    axes[0].set_title("Distribución de Especies", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Especie")
    axes[0].set_ylabel("Número de Pingüinos")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 0.5, str(v), ha="center", fontweight="bold")

    # Panel derecho: misma info desagregada por isla
    island_species = df.groupby(["island", "species"]).size().unstack(fill_value=0)
    island_species.plot(kind="bar", ax=axes[1],
                        color=COLOR_LIST[:3], edgecolor="white", linewidth=1.2)
    axes[1].set_title("Especies por Isla", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Isla")
    axes[1].set_ylabel("Número de Pingüinos")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Especie")

    plt.suptitle("Exploración General — Palmer Penguins",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Cuatro boxplots, segmentados por especie. Permite ver la dispersión, mediana y outliers de cada variable, y evaluar visualmente si separan bien las clases.
def fig2_boxplots(df, output_path="fig2_boxplots.png"):
    attrs = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    labels = [
        "Longitud del Pico (mm)",
        "Profundidad del Pico (mm)",
        "Longitud de Aleta (mm)",
        "Masa Corporal (g)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, attr, label in zip(axes.flatten(), attrs, labels):
        sns.boxplot(data=df, x="species", y=attr, hue="species", legend=False,
                    ax=ax, palette=SPECIES_COLORS, width=0.5)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Especie")
        ax.set_ylabel(label)

    plt.suptitle("Distribución de Atributos por Especie",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Dos diagramas de dispersión que muestran la separabilidad entre especies: uno usando medidas del pico y otro con aleta vs masa.
def fig3_dispersion(df, output_path="fig3_dispersion.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    species_list = df["species"].unique()

    # Pico: longitud vs profundidad
    for i, sp in enumerate(species_list):
        mask = df["species"] == sp
        axes[0].scatter(
            df[mask]["bill_length_mm"], df[mask]["bill_depth_mm"],
            label=sp, color=COLOR_LIST[i], alpha=0.7,
            edgecolors="k", linewidths=0.3,
        )
    axes[0].set_xlabel("Longitud del Pico (mm)")
    axes[0].set_ylabel("Profundidad del Pico (mm)")
    axes[0].set_title("Pico: Longitud vs Profundidad", fontsize=11, fontweight="bold")
    axes[0].legend()

    # Aleta vs masa corporal
    for i, sp in enumerate(species_list):
        mask = df["species"] == sp
        axes[1].scatter(
            df[mask]["flipper_length_mm"], df[mask]["body_mass_g"],
            label=sp, color=COLOR_LIST[i], alpha=0.7,
            edgecolors="k", linewidths=0.3,
        )
    axes[1].set_xlabel("Longitud de Aleta (mm)")
    axes[1].set_ylabel("Masa Corporal (g)")
    axes[1].set_title("Aleta vs Masa Corporal", fontsize=11, fontweight="bold")
    axes[1].legend()

    plt.suptitle("Separabilidad de Clases — Palmer Penguins",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Correlaciones entre los atributos numéricos. Valores cercanos a 1 o -1 indican correlación fuerte. Útil para detectar atributos redundantes.
def fig4_correlacion(df, output_path="fig4_correlacion.png"):
    cols = ["bill_length_mm", "bill_depth_mm",
            "flipper_length_mm", "body_mass_g", "sex_enc"]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        df[cols].corr(),
        annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        ax=ax, linewidths=0.5,
    )
    ax.set_title("Matriz de Correlación — Atributos Numéricos",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Atajo para generar las cuatro gráficas exploratorias de una sola vez.
def generar_todas(df):
    print("\n--- Generando visualizaciones exploratorias ---")
    fig1_distribucion(df)
    fig2_boxplots(df)
    fig3_dispersion(df)
    fig4_correlacion(df)
