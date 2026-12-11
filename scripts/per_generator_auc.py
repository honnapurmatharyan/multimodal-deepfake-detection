# scripts/per_generator_auc.py
import pandas as pd
import os
from sklearn.metrics import roc_auc_score
df = pd.read_csv("scores.csv", header=None, names=["path","score","label"])
# extract generator name from the path assuming ...\generated_audio\<generator>\...
def gen_name(p):
    parts = p.replace("\\","/").split("/")
    if "generated_audio" in parts:
        i = parts.index("generated_audio")
        if i+1 < len(parts): return parts[i+1]
    if "real_audio" in parts:
        return "real"
    return "unknown"
df["gen"] = df["path"].apply(gen_name)
aucs = {}
for g, gdf in df.groupby("gen"):
    if len(gdf["label"].unique())>1:
        auc = roc_auc_score(gdf.label, gdf.score)
    else:
        auc = None
    aucs[g] = (len(gdf), auc)
print("Generator, count, AUC")
for k,v in sorted(aucs.items(), key=lambda x: (-x[1][0], x[0])):
    print(k, v[0], v[1])
