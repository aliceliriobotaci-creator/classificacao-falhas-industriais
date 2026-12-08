import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ALVO = "Machine failure"
CATEGORICAS = ["Type"]
NUMERICAS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
DERIVADAS = [
    "Diferença de temperatura [K]",
    "Potência [W]",
    "Esforço [min·Nm]",
]


def ler_dados(caminho="../data/ai4i2020.csv"):
    return pd.read_csv(caminho)


def adicionar_derivadas(df):
    df = df.copy()
    df["Diferença de temperatura [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Potência [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    df["Esforço [min·Nm]"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return df


def separar_treino_teste(df):
    X = df[CATEGORICAS + NUMERICAS + DERIVADAS]
    y = df[ALVO]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def criar_preprocessador(numericas):
    return ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("numericas", StandardScaler(), numericas),
    ])