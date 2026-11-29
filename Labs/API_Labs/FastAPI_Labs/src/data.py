from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# sklearn's raw name "od280/od315_of_diluted_wines" is not a valid Python
# identifier, so we use a sanitised name everywhere (API field == feature name).
FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]

CLASS_NAMES = ["cultivar_1", "cultivar_2", "cultivar_3"]


def load_data():
    """
    Load the UCI Wine dataset (178 samples, 13 chemical features, 3 cultivars).
    Returns:
        X (numpy.ndarray): Feature matrix, columns ordered as FEATURE_NAMES.
        y (numpy.ndarray): Integer class labels 0, 1, 2.
    """
    X, y = load_wine(return_X_y=True)
    return X, y


def split_data(X, y):
    """
    Stratified 75/25 train/test split so every cultivar is represented in both sets.
    """
    return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
