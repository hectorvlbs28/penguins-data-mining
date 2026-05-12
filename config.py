DATA_PATH = "penguins_raw.csv"

# Atributos que usarán los modelos como variables predictoras.
FEATURES = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "sex_enc",
    "island_enc",
]

# Nombres de los atributos para gráficas y reportes
FEATURE_LABELS = {
    "bill_length_mm": "Longitud del Pico (mm)",
    "bill_depth_mm": "Profundidad del Pico (mm)",
    "flipper_length_mm": "Longitud de Aleta (mm)",
    "body_mass_g": "Masa Corporal (g)",
    "sex_enc": "Sexo (enc)",
    "island_enc": "Isla (enc)",
}

# Variable objetivo
TARGET = "species"

# Colores consistentes para las tres especies en todas las gráficas
SPECIES_COLORS = {
    "Adelie": "#4C72B0",
    "Chinstrap": "#DD8452",
    "Gentoo": "#55A868",
}

# Lista ordenada para indexar por posición cuando sea necesario
COLOR_LIST = list(SPECIES_COLORS.values())

# Proporción del conjunto de prueba en la división train/test
TEST_SIZE = 0.30
RANDOM_SEED = 42

# Número de clusters para K-Means
K_CLUSTERS = 3

IMG_DPI = 200
