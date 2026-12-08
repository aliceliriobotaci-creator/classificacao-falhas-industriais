from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


# Hiperparâmetros escolhidos no notebook 04, seção 3
def criar_modelos():
    return {
        "Dummy": DummyClassifier(),
        "Regressão Logística": LogisticRegression(C=1, max_iter=1000),
        "Árvore de Decisão": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestClassifier(max_depth=10, min_samples_leaf=1, random_state=42),
    }