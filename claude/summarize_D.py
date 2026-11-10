import pandas as pd, json, glob
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
D = "height_attacker_comparison/static_blur/"
for f in ["headline.csv", "all_attackers.csv", "vs_ABC.csv"]:
    print("=====", f); print(pd.read_csv(D + f).round(3))
m = pd.concat([pd.read_csv(f) for f in glob.glob(D + "methods_*.csv")])
print("===== methods"); print(m.round(3))
a = pd.concat([pd.read_csv(f) for f in glob.glob(D + "attacks_*.csv")])
for c in ["mae", "ci_lo", "ci_hi"]:
    a[c] *= 100
print("===== seen, mean over configs (cm)")
s = a[a.protocol == "seen"]
print(s.pivot_table(index="method", columns="attacker", values="mae").round(1))
print(s.pivot_table(index="method", columns="attacker", values="id_acc").round(2))
print("===== seen per config, min over attackers")
print(s.groupby(["config", "method"]).mae.min().unstack(0).round(1))
print("===== lopo (cm)")
l = a[a.protocol == "lopo"]
print(l.pivot_table(index="method", columns=["config", "attacker"], values="mae").round(1))
c = pd.read_csv(D + "cross_setup.csv")
print("===== cross setup"); print(c.columns.tolist())
num = [x for x in c.columns if c[x].dtype != object]
print(c.round(3).to_string())
r = json.load(open("results_height_blur/results.json"))
print("===== dataset2"); print(json.dumps(r, indent=1)[:6000])
