import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from config import FEATURES, IMG_DPI


class OneRule:
    def __init__(self, n_bins: int = 6):
        # n_bins controla cuántos intervalos se crean por atributo.
        self.n_bins = n_bins
        self.best_attr = None
        self.best_bins = None
        self.rule_map = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Recorre cada atributo, discretiza sus valores en intervalos
        y calcula qué clase es mayoritaria en cada bucket.
        El atributo con menor tasa de error en entrenamiento es el
        que se guarda como regla final.
        """
        best_error = float("inf")

        for attr in range(X.shape[1]):
            lo = X[:, attr].min()
            hi = X[:, attr].max() + 1e-9  # pequeño margen para incluir el máximo
            bins = np.linspace(lo, hi, self.n_bins + 1)

            # Asignamos cada valor a su bucket (0-indexed)
            buckets = np.clip(np.digitize(X[:, attr], bins) - 1, 0, self.n_bins - 1)

            # Clase mayoritaria por bucket
            rule_map = {}
            for b in range(self.n_bins):
                mask = buckets == b
                if mask.any():
                    cls, cnt = np.unique(y[mask], return_counts=True)
                    rule_map[b] = cls[np.argmax(cnt)]
                else:
                    rule_map[b] = 0  # fallback si el bucket está vacío

            preds = np.array([rule_map[b] for b in buckets])
            error = np.mean(preds != y)

            if error < best_error:
                best_error = error
                self.best_attr = attr
                self.best_bins = bins
                self.rule_map = rule_map

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Aplica la regla aprendida al conjunto de prueba.
        buckets = np.clip(
            np.digitize(X[:, self.best_attr], self.best_bins) - 1,
            0, self.n_bins - 1,
        )
        return np.array([self.rule_map[b] for b in buckets])

    def print_rule(self, class_names: list):
        # Imprime la regla aprendida en formato legible.
        attr_name = FEATURES[self.best_attr]
        print(f"\nAtributo seleccionado: {attr_name}")
        print("Regla (intervalo → clase predicha):")
        for b in range(self.n_bins):
            lo = self.best_bins[b]
            hi = self.best_bins[b + 1]
            print(f"  [{lo:.2f} – {hi:.2f}] → {class_names[self.rule_map[b]]}")


def plot_confusion(y_test, y_pred, class_names,
                   output_path="fig5_1r_confusion.png"):
    # Genera y guarda la matriz de confusión para 1R.
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=class_names,
    ).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Matriz de Confusión — 1R (Penguins)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")
