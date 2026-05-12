import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import prepare
from visualizacion import generar_todas
from evaluacion import calcular_metricas, comparar

from modelos.one_rule import OneRule, plot_confusion as cm_1r
from modelos.naive_bayes import entrenar as nb_train, evaluar as nb_eval, plot_confusion as cm_nb
from modelos.decision_tree import entrenar as dt_train, evaluar as dt_eval, plot_confusion as cm_dt
from modelos.decision_tree import plot_tree_visual, plot_importancia
from modelos.kmeans import entrenar as km_train, interpretar as km_interpretar
from modelos.kmeans import plot_clusters, plot_elbow


def main():
    print("=" * 60)
    print("  ACTIVIDAD FINAL — Palmer Penguins")
    print("  Minería de Datos | Jesús Héctor Villalobos Valenzuela")
    print("=" * 60)

    # 1. Carga y preprocesamiento
    print("\n[1/5] Carga y preprocesamiento de datos")
    df, encoders, X, y, X_train, X_test, y_train, y_test, class_names = prepare()

    # 2. Visualizaciones exploratorias
    print("\n[2/5] Generando visualizaciones exploratorias")
    generar_todas(df)

    # 3. Clasificación
    print("\n[3/5] Entrenando modelos de clasificación")
    resultados = []

    # 3a. 1R (One Rule)
    print("\n  → 1R (One Rule)")
    model_1r = OneRule(n_bins=6)
    model_1r.fit(X_train, y_train)
    model_1r.print_rule(class_names)
    y_pred_1r = model_1r.predict(X_test)
    cm_1r(y_test, y_pred_1r, class_names)
    resultados.append(calcular_metricas(y_test, y_pred_1r, "1R"))

    # 3b. Naive Bayes
    print("\n  → Naive Bayes")
    model_nb = nb_train(X_train, y_train)
    y_pred_nb = nb_eval(model_nb, X_test, y_test, class_names)
    cm_nb(y_test, y_pred_nb, class_names)
    resultados.append(calcular_metricas(y_test, y_pred_nb, "Naive Bayes"))

    # 3c. Árbol de Decisión
    print("\n  → Árbol de Decisión")
    model_dt = dt_train(X_train, y_train, max_depth=4)
    y_pred_dt, importancias = dt_eval(model_dt, X_test, y_test, class_names)
    cm_dt(y_test, y_pred_dt, class_names)
    plot_tree_visual(model_dt, class_names)
    plot_importancia(importancias)
    resultados.append(calcular_metricas(y_test, y_pred_dt, "Árbol de Decisión"))

    # 4. Clustering K-Means
    print("\n[4/5] K-Means Clustering")
    model_km, scaler = km_train(X)
    labels, cross = km_interpretar(model_km, df)
    plot_clusters(X, labels, model_km, scaler, df, class_names)
    plot_elbow(X, scaler)

    # 5. Comparación final
    print("\n[5/5] Comparación de algoritmos")
    comparar(resultados)

    print("\n" + "=" * 60)
    print("  Proceso completado. Todas las gráficas fueron generadas.")
    print("  Para el dashboard ejecuta: streamlit run dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
