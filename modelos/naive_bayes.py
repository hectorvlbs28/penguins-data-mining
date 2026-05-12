import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from config import IMG_DPI


# Crea y entrena el modelo Naive Bayes Gaussiano. El entrenamiento es muy rápido porque solo calcula medias y varianzas por clase.
def entrenar(X_train, y_train) -> GaussianNB:
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model


# Genera predicciones e imprime el reporte completo por clase, incluyendo precisión, recall y F1-score para cada especie.
def evaluar(model: GaussianNB, X_test, y_test, class_names: list):
    y_pred = model.predict(X_test)

    print("\nReporte de clasificación — Naive Bayes:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    return y_pred


# Genera y guarda la matriz de confusión para Naive Bayes.
def plot_confusion(y_test, y_pred, class_names,
                   output_path="fig6_nb_confusion.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=class_names,
    ).plot(ax=ax, colorbar=False, cmap="Greens")
    ax.set_title("Matriz de Confusión — Naive Bayes (Penguins)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")
