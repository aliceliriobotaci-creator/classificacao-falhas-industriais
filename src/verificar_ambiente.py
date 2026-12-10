import importlib

for nome in ["pandas", "numpy", "matplotlib", "seaborn", "sklearn"]:
    try:
        modulo = importlib.import_module(nome)
        print("[OK]  ", nome)
    except ImportError:
        print("[ERRO]", nome, "não instalado")