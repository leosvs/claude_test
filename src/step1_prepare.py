"""Etapa 1: validação, tratamento e split 70/30 estratificado pelos 3 braços."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
df = pd.read_csv(ROOT / "data/raw/hillstrom_original.csv")
ref = pd.read_csv(ROOT / "data/raw/hillstrom_sklift.csv.gz")
pd.testing.assert_frame_equal(df, ref, check_dtype=False)
print("cópias original e scikit-uplift idênticas; shape:", df.shape)

print("ausentes:", int(df.isna().sum().sum()))
# Sem ID de cliente: linhas iguais podem ser pessoas diferentes; são mantidas.
print("linhas repetidas (excedentes):", int(df.duplicated().sum()))
assert set(df.segment) == {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
for c in ["mens", "womens", "newbie", "visit", "conversion"]:
    assert set(df[c]) <= {0, 1}, c
print("recency:", df.recency.min(), "-", df.recency.max(),
      "| history:", df.history.min(), "-", df.history.max())
print("conversão sem visita:", int(((df.conversion == 1) & (df.visit == 0)).sum()),
      "| gasto>0 sem conversão:", int(((df.spend > 0) & (df.conversion == 0)).sum()),
      "| conversão com gasto 0:", int(((df.conversion == 1) & (df.spend <= 0)).sum()))
print("clientes com history no piso 29.99 (%):", round((df.history == 29.99).mean() * 100, 2))

df.insert(0, "row_id", range(len(df)))
df["treatment"] = (df.segment != "No E-Mail").astype(int)
tr, te = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df.segment)
out = ROOT / "data/processed"
tr.to_parquet(out / "train.parquet", index=False)
te.to_parquet(out / "test.parquet", index=False)
print("\nbraços:\n", pd.DataFrame({"total": df.segment.value_counts(),
      "treino": tr.segment.value_counts(), "teste": te.segment.value_counts()}))

# Outcomes resumidos APENAS no treino.
r = tr.groupby("treatment").agg(n=("visit", "size"), visit=("visit", "mean"),
                               conversion=("conversion", "mean"), spend=("spend", "mean"))
r["n_teste"] = te.groupby("treatment").size()
r["conversoes_esperadas_teste"] = r.n_teste * r.conversion
r["visitas_esperadas_teste"] = r.n_teste * r.visit
print("\nTREINO:\n", r.round(5).T)
r.to_csv(ROOT / "results/tables/step1_train_rates.csv")
