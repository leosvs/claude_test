from common import *
d=pd.read_parquet(ROOT/"results/simulation.parquet"); K=["form","cv","rho","rate","n","rep"]
print(len(d), d.groupby(K[:-1]).ngroups, "dups", d.duplicated(K+["model"]).sum(), d.model.value_counts().to_dict())
print("cv0 max|qini|", d[d.cv==0].qini.abs().max())
p=d.pivot_table(index=K,columns="model",values="qini"); print("max acima do oraculo", p.drop(columns="oracle").sub(p.oracle,axis=0).max().max())
print("faltantes", p.isna().sum().to_dict(), "| perdidos em", p[p["S logit"].isna()].reset_index().groupby(["rate","n"]).size().to_dict())
print(d[d.model=="oracle"].groupby(["cv","rho"])[["real_cv","real_rho","neg"]].mean().round(2))
m=pd.read_csv(TAB/"simulation_map.csv"); m=m[m.cv>0]; m["ev"]=(m.n*m.rate/3).round()
print(m.groupby(["family","form","rho"]).qini.mean().unstack().round(3)); print(m[m.rate==.005].groupby(["family","n","rho"]).verdict.value_counts().unstack(fill_value=0).to_string())
