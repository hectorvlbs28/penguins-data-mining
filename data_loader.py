"""
Responsable de leer el CSV, aplicar limpieza y preparar los datos
para que los demás módulos los reciban listos para usar.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from config import DATA_PATH, FEATURES, TARGET, TEST_SIZE, RANDOM_SEED


# Lee el dataset desde el CSV local y elimina filas incompletas
def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in ['rowid', 'year'] if c in df.columns])
    df['sex'] = df['sex'].str.capitalize()

    filas_originales = len(df)
    df = df.dropna().reset_index(drop=True)
    filas_eliminadas = filas_originales - len(df)
    
    print(f"Dataset cargado: {filas_originales} registros originales.")
    if filas_eliminadas > 0:
        print(f"  → {filas_eliminadas} filas eliminadas por valores faltantes.")
    else:
        print("  → Sin valores faltantes. Dataset completo.")

    return df


# Convierte las columnas categóricas (sex, island) a valores numéricos usando LabelEncoder para que los modelos puedan procesarlas.
def encode_categorical(df: pd.DataFrame):
    le_sex = LabelEncoder()
    le_island = LabelEncoder()
    le_species = LabelEncoder()

    df = df.copy()
    df["sex_enc"] = le_sex.fit_transform(df["sex"])
    df["island_enc"] = le_island.fit_transform(df["island"])
    df["species_enc"] = le_species.fit_transform(df[TARGET])

    encoders = {
        "sex": le_sex,
        "island": le_island,
        "species": le_species,
    }

    return df, encoders


# Separa el DataFrame en matriz de atributos X y vector de clases y usa los features definidos en config.py para mantener consistencia.
def get_X_y(df: pd.DataFrame, encoders: dict):
    X = df[FEATURES].values
    y = encoders["species"].transform(df[TARGET].values)
    return X, y


# Divide en conjunto de entrenamiento y prueba de forma estratificada, garantiza la misma proporción de clases en ambos subconjuntos.
def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    print(f"\nDivisión de datos (70/30):")
    print(f"  Entrenamiento : {len(X_train)} instancias")
    print(f"  Prueba        : {len(X_test)} instancias")
    return X_train, X_test, y_train, y_test


# Función de conveniencia que ejecuta todo el pipeline de preparación en orden y retorna lo necesario para el resto del proyecto.–
def prepare():
    df_raw = load_and_clean()
    df, encoders = encode_categorical(df_raw)

    print(f"\nDistribución de clases:")
    for sp, count in df[TARGET].value_counts().items():
        print(f"  {sp}: {count} instancias")

    X, y = get_X_y(df, encoders)
    X_train, X_test, y_train, y_test = split_data(X, y)

    class_names = list(encoders["species"].classes_)

    return df, encoders, X, y, X_train, X_test, y_train, y_test, class_names
