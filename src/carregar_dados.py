import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"

df = pd.read_csv(URL)
df.to_csv("data/ai4i2020.csv", index=False)
print(df.shape)
