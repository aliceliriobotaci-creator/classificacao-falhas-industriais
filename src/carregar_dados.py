from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"

Path("data").mkdir(exist_ok=True)
df = pd.read_csv(URL)
df.to_csv("data/ai4i2020.csv", index=False)
print(df.shape)