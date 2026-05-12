import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report,
                             precision_score, recall_score)
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Palmer Penguins — Minería de Datos",
    page_icon="🐧",
    layout="wide"
)

COLORS = ['#4C72B0', '#DD8452', '#55A868']
FEATURES = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm',
            'body_mass_g', 'sex_enc', 'island_enc']


@st.cache_data
def load_data():
    df = pd.read_csv('penguins_raw.csv')
    df = df.dropna().reset_index(drop=True)
    le_sex = LabelEncoder()
    le_island = LabelEncoder()
    le_species = LabelEncoder()
    df['sex_enc'] = le_sex.fit_transform(df['sex'])
    df['island_enc'] = le_island.fit_transform(df['island'])
    df['species_enc'] = le_species.fit_transform(df['species'])
    return df, le_species


df, le_species = load_data()
class_names = list(le_species.classes_)

# Sidebar con descripción del dataset
st.sidebar.title("🐧 Palmer Penguins")
st.sidebar.markdown("---")
st.sidebar.subheader("Sobre el dataset")
st.sidebar.markdown(
    "Dataset recopilado por la **Dra. Kristen Gorman** en la Estación Palmer "
    "de la Antártida (2007–2009). Contiene mediciones morfológicas de tres "
    "especies de pingüinos en tres islas del archipiélago Palmer."
)
st.sidebar.markdown("**Características:**")
st.sidebar.markdown(
    f"- 📦 **Instancias:** {len(df)}\n- 📐 **Atributos:** 6\n- 🏷️ **Clases:** 3 especies\n- 🏝️ **Islas:** Biscoe, Dream, Torgersen")
st.sidebar.markdown("**Variables del dataset:**")
st.sidebar.markdown(
    "| Variable | Descripción |\n|---|---|\n"
    "| bill_length_mm | Longitud del pico |\n"
    "| bill_depth_mm | Profundidad del pico |\n"
    "| flipper_length_mm | Longitud de aleta |\n"
    "| body_mass_g | Masa corporal |\n"
    "| sex | Sexo del individuo |\n"
    "| island | Isla de procedencia |"
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Distribución de especies:**")
for sp, count in df['species'].value_counts().items():
    st.sidebar.markdown(f"- {sp}: **{count}** individuos")
st.sidebar.markdown("---")
st.sidebar.caption("Minería de Datos | Mayo 2026")

# Header
st.title("🐧 Palmer Penguins — Análisis de Minería de Datos")
st.markdown("**Minería de Datos** | Jesús Héctor Villalobos Valenzuela | Mayo 2026")
st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Exploración", "🤖 Clasificación", "🔵 Clustering", "📈 Comparación", "🔮 Predicción"
])

# Tab 1 — Exploración del dataset
with tab1:
    st.header("Exploración del Dataset")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total instancias", len(df))
    col2.metric("Atributos", 6)
    col3.metric("Especies", df['species'].nunique())
    col4.metric("Islas", df['island'].nunique())
    st.markdown("---")
    st.subheader("Vista del dataset")
    st.dataframe(
        df[['species', 'island', 'sex', 'bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']].head(
            20), use_container_width=True)
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Distribución de especies")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df['species'].value_counts()
        ax.bar(counts.index, counts.values, color=COLORS[:len(counts)], edgecolor='white')
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
        ax.set_xlabel("Especie");
        ax.set_ylabel("Cantidad");
        ax.set_title("Pingüinos por especie")
        st.pyplot(fig);
        plt.close()
    with col_b:
        st.subheader("Distribución por isla")
        fig, ax = plt.subplots(figsize=(6, 4))
        cross = df.groupby(['island', 'species']).size().unstack(fill_value=0)
        cross.plot(kind='bar', ax=ax, color=COLORS[:3], edgecolor='white')
        ax.set_xlabel("Isla");
        ax.set_ylabel("Cantidad");
        ax.set_title("Especies por isla")
        ax.tick_params(axis='x', rotation=0);
        ax.legend(title='Especie')
        st.pyplot(fig);
        plt.close()
    st.markdown("---")
    st.subheader("Distribución de atributos por especie")
    attr_sel = st.selectbox("Selecciona un atributo:",
                            ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g'])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x='species', y=attr_sel, hue='species', legend=False, ax=ax, palette=COLORS, width=0.5)
    ax.set_title(f'Distribución de {attr_sel} por especie')
    st.pyplot(fig);
    plt.close()
    st.markdown("---")
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Diagrama de dispersión")
        x_attr = st.selectbox("Eje X", ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g'],
                              key='xa')
        y_attr = st.selectbox("Eje Y", ['flipper_length_mm', 'body_mass_g', 'bill_depth_mm', 'bill_length_mm'],
                              key='ya')
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, sp in enumerate(df['species'].unique()):
            mask = df['species'] == sp
            ax.scatter(df[mask][x_attr], df[mask][y_attr], label=sp, color=COLORS[i % 3], alpha=0.7, edgecolors='k',
                       linewidths=0.3)
        ax.set_xlabel(x_attr);
        ax.set_ylabel(y_attr);
        ax.legend();
        ax.set_title(f'{x_attr} vs {y_attr}')
        st.pyplot(fig);
        plt.close()
    with col_d:
        st.subheader("Matriz de correlación")
        fig, ax = plt.subplots(figsize=(6, 4))
        corr = df[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 'sex_enc']].corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, linewidths=0.5)
        st.pyplot(fig);
        plt.close()

# Tab 2 — Clasificación
with tab2:
    st.header("Clasificación Supervisada")
    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        algo = st.selectbox("Algoritmo", ["1R (One Rule)", "Naive Bayes", "Árbol de Decisión"])
    with col_cfg2:
        test_size = st.slider("Porcentaje de prueba (%)", 10, 40, 30) / 100
        max_depth = st.slider("Profundidad máxima (Árbol)", 1, 10, 4)
    st.markdown("---")
    X = df[FEATURES].values
    y = le_species.transform(df['species'].values)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    if algo == "1R (One Rule)":
        def train_1r(Xtr, ytr, n_bins=6):
            best_attr, best_error, best_bins, best_map = None, float('inf'), None, {}
            for a in range(Xtr.shape[1]):
                lo, hi = Xtr[:, a].min(), Xtr[:, a].max() + 1e-9
                bins = np.linspace(lo, hi, n_bins + 1)
                bkts = np.clip(np.digitize(Xtr[:, a], bins) - 1, 0, n_bins - 1)
                rmap = {b: (ytr[bkts == b][np.argmax(np.bincount(ytr[bkts == b]))] if (bkts == b).any() else 0) for b in
                        range(n_bins)}
                err = np.mean([rmap[b] for b in bkts] != ytr)
                if err < best_error: best_error, best_attr, best_bins, best_map = err, a, bins, rmap
            return best_attr, best_bins, best_map


        ba, bb, bm = train_1r(X_train, y_train)
        bkts = np.clip(np.digitize(X_test[:, ba], bb) - 1, 0, 5)
        y_pred = np.array([bm[b] for b in bkts])
        st.info(f"✅ Atributo seleccionado por 1R: **{FEATURES[ba]}**")
    elif algo == "Naive Bayes":
        model = GaussianNB();
        model.fit(X_train, y_train);
        y_pred = model.predict(X_test)
    else:
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train);
        y_pred = model.predict(X_test)
        fig, ax = plt.subplots(figsize=(16, 6))
        plot_tree(model, feature_names=FEATURES, class_names=class_names, filled=True, rounded=True, ax=ax, fontsize=8)
        ax.set_title("Árbol de Decisión");
        st.pyplot(fig);
        plt.close()
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{acc * 100:.2f}%");
    col2.metric("Precisión", f"{prec * 100:.2f}%");
    col3.metric("Recall", f"{rec * 100:.2f}%")
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=class_names).plot(ax=ax, colorbar=False,
                                                                                              cmap='Blues')
    ax.set_title(f'Matriz de Confusión — {algo}');
    st.pyplot(fig);
    plt.close()
    st.subheader("Reporte por clase")
    df_report = pd.DataFrame(classification_report(y_test, y_pred, target_names=class_names, output_dict=True)).T.round(
        3)
    st.dataframe(df_report, use_container_width=True)

# Tab 3 — Clustering K-MEANS
with tab3:
    st.header("Clustering — K-Means")
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        k = st.slider("Número de clusters (k)", 2, 6, 3)
    with col_cfg2:
        x_attr_km = st.selectbox("Eje X", FEATURES[:4], key='xkm')
    with col_cfg3:
        y_attr_km = st.selectbox("Eje Y", FEATURES[:4], index=2, key='ykm')
    st.markdown("---")
    X_km = df[FEATURES].values
    scaler = StandardScaler();
    X_norm = scaler.fit_transform(X_km)
    km = KMeans(n_clusters=k, random_state=42, n_init=10);
    km.fit(X_norm);
    labels = km.labels_
    xi = FEATURES.index(x_attr_km);
    yi = FEATURES.index(y_attr_km)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Clases Reales")
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, sp in enumerate(df['species'].unique()):
            mask = df['species'].values == sp
            ax.scatter(X_km[mask, xi], X_km[mask, yi], label=sp, color=COLORS[i % 3], alpha=0.7, edgecolors='k',
                       linewidths=0.3)
        ax.set_xlabel(x_attr_km);
        ax.set_ylabel(y_attr_km);
        ax.legend();
        ax.set_title("Especies reales")
        st.pyplot(fig);
        plt.close()
    with col2:
        st.subheader(f"Clusters K-Means (k={k})")
        km_colors = ['#9467BD', '#E377C2', '#17BECF', '#BCBD22', '#7F7F7F', '#F7B6D2']
        fig, ax = plt.subplots(figsize=(6, 4))
        for i in range(k):
            mask = labels == i
            ax.scatter(X_km[mask, xi], X_km[mask, yi], label=f'Cluster {i}', color=km_colors[i], alpha=0.7,
                       edgecolors='k', linewidths=0.3)
        centers_orig = scaler.inverse_transform(km.cluster_centers_)
        ax.scatter(centers_orig[:, xi], centers_orig[:, yi], c='black', marker='X', s=200, label='Centroides', zorder=5)
        ax.set_xlabel(x_attr_km);
        ax.set_ylabel(y_attr_km);
        ax.legend();
        ax.set_title(f"K-Means k={k}")
        st.pyplot(fig);
        plt.close()
    st.subheader("Correspondencia clusters vs especies")
    cross = pd.crosstab(pd.Series(labels, name='Cluster'), pd.Series(df['species'].values, name='Especie'))
    st.dataframe(cross, use_container_width=True)
    st.markdown("---")
    st.subheader("Método del Codo")
    inertias = [KMeans(n_clusters=ki, random_state=42, n_init=10).fit(X_norm).inertia_ for ki in range(1, 8)]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(range(1, 8), inertias, 'o-', color='#4C72B0', linewidth=2)
    ax.axvline(x=k, color='red', linestyle='--', alpha=0.7, label=f'k={k} seleccionado')
    ax.set_xlabel('k');
    ax.set_ylabel('Inercia');
    ax.set_title('Método del Codo');
    ax.legend()
    st.pyplot(fig);
    plt.close()

# Tab 4 — Comparación de algoritmos de clasificación
with tab4:
    st.header("Comparación de Algoritmos")
    X_all = df[FEATURES].values;
    y_all = le_species.transform(df['species'].values)
    Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.3, random_state=42, stratify=y_all)


    def quick_1r(Xtr, ytr, Xte, n_bins=6):
        best_attr, best_error, best_bins, best_map = None, float('inf'), None, {}
        for a in range(Xtr.shape[1]):
            lo, hi = Xtr[:, a].min(), Xtr[:, a].max() + 1e-9;
            bins = np.linspace(lo, hi, n_bins + 1)
            bkts = np.clip(np.digitize(Xtr[:, a], bins) - 1, 0, n_bins - 1)
            rmap = {b: (ytr[bkts == b][np.argmax(np.bincount(ytr[bkts == b]))] if (bkts == b).any() else 0) for b in
                    range(n_bins)}
            err = np.mean([rmap[b] for b in bkts] != ytr)
            if err < best_error: best_error, best_attr, best_bins, best_map = err, a, bins, rmap
        bkts_te = np.clip(np.digitize(Xte[:, best_attr], best_bins) - 1, 0, n_bins - 1)
        return np.array([best_map[b] for b in bkts_te])


    y1r = quick_1r(Xtr, ytr, Xte);
    ynb = GaussianNB().fit(Xtr, ytr).predict(Xte)
    ydt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xtr, ytr).predict(Xte)
    results = {'1R': [accuracy_score(yte, y1r), precision_score(yte, y1r, average='macro', zero_division=0),
                      recall_score(yte, y1r, average='macro', zero_division=0)],
               'Naive Bayes': [accuracy_score(yte, ynb), precision_score(yte, ynb, average='macro', zero_division=0),
                               recall_score(yte, ynb, average='macro', zero_division=0)],
               'Árbol Decisión': [accuracy_score(yte, ydt), precision_score(yte, ydt, average='macro', zero_division=0),
                                  recall_score(yte, ydt, average='macro', zero_division=0)]}
    df_res = pd.DataFrame(results, index=['Accuracy', 'Precisión', 'Recall']).T * 100;
    df_res = df_res.round(2)
    df_res.columns = ['Accuracy (%)', 'Precisión (%)', 'Recall (%)']
    st.dataframe(df_res.style.highlight_max(axis=0, color='#d4edda'), use_container_width=True)
    fig, ax = plt.subplots(figsize=(9, 5));
    algs = list(results.keys());
    x = np.arange(len(algs));
    w = 0.25
    ax.bar(x - w, df_res['Accuracy (%)'], w, label='Accuracy', color='#4C72B0')
    ax.bar(x, df_res['Precisión (%)'], w, label='Precisión', color='#55A868')
    ax.bar(x + w, df_res['Recall (%)'], w, label='Recall', color='#DD8452')
    for bars in ax.containers: ax.bar_label(bars, fmt='%.1f%%', fontsize=8, padding=2)
    ax.set_xticks(x);
    ax.set_xticklabels(algs);
    ax.set_ylim(0, 115);
    ax.set_ylabel('%');
    ax.legend()
    ax.set_title('Comparación de métricas — Palmer Penguins', fontweight='bold');
    ax.grid(axis='y', alpha=0.4)
    st.pyplot(fig);
    plt.close()
    st.markdown("---")
    st.subheader("Importancia de atributos — Árbol de Decisión")
    dt_model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xtr, ytr)
    fi = pd.Series(dt_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 3));
    fi.plot(kind='barh', ax=ax, color='#4C72B0', edgecolor='white')
    ax.set_title('Importancia de atributos');
    ax.set_xlabel('Importancia (Gini)')
    st.pyplot(fig);
    plt.close()

# Tab 5 — Predicción de especie para nuevas medidas
with tab5:
    st.header("🔮 Predicción de Especie")
    st.markdown("Ingresa las medidas de un pingüino y los modelos predecirán su especie.")
    col1, col2 = st.columns(2)
    with col1:
        bill_l = st.slider("Longitud del pico (mm)", 30.0, 60.0, 45.0, 0.1)
        bill_d = st.slider("Profundidad del pico (mm)", 12.0, 22.0, 17.0, 0.1)
        flipper = st.slider("Longitud de aleta (mm)", 170, 235, 200)
    with col2:
        mass = st.slider("Masa corporal (g)", 2500, 6500, 4000, 50)
        sex = st.selectbox("Sexo", ['Male', 'Female'])
        island = st.selectbox("Isla", ['Biscoe', 'Dream', 'Torgersen'])
    sex_enc = 1 if sex == 'Male' else 0;
    island_enc = ['Biscoe', 'Dream', 'Torgersen'].index(island)
    nuevo = np.array([[bill_l, bill_d, flipper, mass, sex_enc, island_enc]])
    X_all2 = df[FEATURES].values;
    y_all2 = le_species.transform(df['species'].values)
    if st.button("🐧 Predecir especie", type='primary'):
        nb_pred = GaussianNB().fit(X_all2, y_all2).predict(nuevo)[0]
        dt_pred = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_all2, y_all2).predict(nuevo)[0]
        col_a, col_b = st.columns(2);
        emoji = ['🔵', '🟠', '🟢']
        with col_a:
            st.success(f"**Naive Bayes** → {emoji[nb_pred]} **{class_names[nb_pred]}**")
        with col_b:
            st.success(f"**Árbol de Decisión** → {emoji[dt_pred]} **{class_names[dt_pred]}**")
        if nb_pred == dt_pred:
            st.balloons();
            st.info(f"✅ Ambos modelos coinciden: **{class_names[nb_pred]}**")
        else:
            st.warning("⚠️ Los modelos no coinciden. El caso puede estar en zona de incertidumbre.")

st.markdown("---")
st.caption("Minería de Datos — Jesús Héctor Villalobos Valenzuela | Mayo 2026 | Palmer Penguins Dataset")
