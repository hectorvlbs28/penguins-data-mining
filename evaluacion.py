import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score

from config import IMG_DPI


def calcular_metricas(y_test: np.ndarray,
                      y_pred: np.ndarray,
                      nombre: str) -> dict:
    """
    Calcula accuracy, precisión y recall para un conjunto de predicciones.
    Usa promedio 'macro' para tratar a todas las clases por igual,
    sin importar cuántas instancias tiene cada una.
    """
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"\n  {nombre}:")
    print(f"    Accuracy  : {acc * 100:.2f}%")
    print(f"    Precisión : {prec * 100:.2f}%")
    print(f"    Recall    : {rec * 100:.2f}%")

    return {"nombre": nombre, "accuracy": acc, "precision": prec, "recall": rec}


def comparar(resultados: list, output_path="fig12_comparacion.png"):
    """
    Recibe una lista de diccionarios con métricas por algoritmo y
    genera una gráfica de barras agrupadas para compararlos.
    """
    nombres = [r["nombre"] for r in resultados]
    accs = [r["accuracy"] * 100 for r in resultados]
    precs = [r["precision"] * 100 for r in resultados]
    recs = [r["recall"] * 100 for r in resultados]

    x = np.arange(len(nombres))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w, accs, w, label="Accuracy", color="#4C72B0")
    bars2 = ax.bar(x, precs, w, label="Precisión", color="#55A868")
    bars3 = ax.bar(x + w, recs, w, label="Recall", color="#DD8452")

    # Etiquetas de valor encima de cada barra
    for bar in [*bars1, *bars2, *bars3]:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%",
            ha="center", va="bottom", fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(nombres)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparación de Métricas — Palmer Penguins",
                 fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")

    print("\n--- Resumen comparativo ---")
    print(f"{'Algoritmo':<22} {'Accuracy':>10} {'Precisión':>10} {'Recall':>10}")
    print("-" * 54)
    for r in resultados:
        print(f"{r['nombre']:<22} {r['accuracy'] * 100:>9.2f}%"
              f" {r['precision'] * 100:>9.2f}% {r['recall'] * 100:>9.2f}%")

    mejor = max(resultados, key=lambda r: r["accuracy"])
    print(f"\n→ Mejor modelo por accuracy: {mejor['nombre']} "
          f"({mejor['accuracy'] * 100:.2f}%)")
