import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from config import FEATURES, IMG_DPI


# Entrena el árbol con profundidad máxima controlada. Sin límite de profundidad el árbol haría overfitting, memorizaría el conjunto de entrenamiento en vez de generalizar.
def entrenar(X_train, y_train, max_depth: int = 4) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    return model


# Genera predicciones, imprime el reporte y muestra qué atributos el árbol consideró más relevantes para tomar decisiones.
def evaluar(model: DecisionTreeClassifier, X_test, y_test, class_names: list):
    y_pred = model.predict(X_test)

    print("\nReporte de clasificación — Árbol de Decisión:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # La importancia indica cuánto redujo cada atributo la impureza del árbol
    importancias = pd.Series(model.feature_importances_, index=FEATURES)
    importancias = importancias.sort_values(ascending=False)
    print("Importancia de atributos:")
    for feat, val in importancias.items():
        print(f"  {feat:<22}: {val:.4f}")

    return y_pred, importancias


# Renderiza el árbol de decisión completo con los nodos coloreados por clase.
def plot_tree_visual(model, class_names,
                     output_path="fig8_arbol.png"):
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(
        model,
        feature_names=FEATURES,
        class_names=class_names,
        filled=True,
        rounded=True,
        ax=ax,
        fontsize=8,
    )
    ax.set_title("Árbol de Decisión — Palmer Penguins",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Gráfica horizontal de barras con la importancia de cada atributo.
def plot_importancia(importancias: pd.Series,
                     output_path="fig9_importancia.png"):
    fig, ax = plt.subplots(figsize=(8, 4))
    importancias.sort_values().plot(
        kind="barh", ax=ax, color="#4C72B0", edgecolor="white"
    )
    ax.set_title("Importancia de Atributos — Árbol de Decisión",
                 fontweight="bold")
    ax.set_xlabel("Importancia (reducción de impureza Gini)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")


# Genera y guarda la matriz de confusión del árbol de decisión.
def plot_confusion(y_test, y_pred, class_names,
                   output_path="fig7_dt_confusion.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=class_names,
    ).plot(ax=ax, colorbar=False, cmap="Oranges")
    ax.set_title("Matriz de Confusión — Árbol de Decisión (Penguins)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=IMG_DPI, bbox_inches="tight")
    plt.close()
    print(f"✅ {output_path} guardado")
