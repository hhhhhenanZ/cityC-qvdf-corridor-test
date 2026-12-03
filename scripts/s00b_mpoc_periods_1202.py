"""Step 0b (2026-12-02): MPO C's own link results of periods 6, 7, 8 (14-16, 16-18, 18-20 h) for the I-55 SB MPO C links.
Reads (not changed): MPOC_model/scen100/emmenet_highway_scen100.zip (network_p6..p8.txt: length, lanes, vdf, ul1, ul2, ul3;
attribs_p6..p8.txt: @speed, @emcap, @vadt, timau) and the class-volume file in inputs/05_network_mpoc_pm/.
Writes inputs/05_network_mpoc_pm/mpoc_p6_p7_p8_I55SB.csv: one row per MPO C link and period, with
  V_veq = sum of the 8 class columns (vehicle equivalents; the V of MPO C's link-time functions, task A7),
  V_veh = @vadt (vehicles), timau (MPO C's final link time, min), speed_mph = 60 length / timau,
  timau_recalc = MPO C fd(V_veq, ul1, ul2, ul3) from _original/mpoc_vdf.py (check).
Usage: python s00b_mpoc_periods_1202.py   (the network zip path is read from ../_private/local_sources.json)
"""
import io, json, os, sys, zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_original"))
from mpoc_vdf import link_time  # noqa: E402
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))   # project data root
INP = os.path.join(HERE, "..", "inputs")
_CFG = json.load(open(os.path.join(HERE, "..", "_private", "local_sources.json")))   # local only
Z = zipfile.ZipFile(os.path.join(ROOT, _CFG["sources"]["mpo_highway_zip"]))
op = lambda n: io.TextIOWrapper(Z.open(n), encoding="utf-8", errors="ignore")
chain = pd.read_csv(os.path.join(INP, "04_mapping", "chain_I55SB_tmc_city_mpoc.csv"))
ids = set(chain.mpoc_id)
CLS = ["avauv", "avh2v", "avh3v", "avbqv", "avlqv", "avmqv", "avhqv", "busveq"]
V = pd.read_csv(os.path.join(INP, "05_network_mpoc_pm", "scen100_link_volume_by_vehtype.csv"))
V["mpoc_id"] = V.i_node.astype(str) + "-" + V.j_node.astype(str)
V = V[V.mpoc_id.isin(ids) & V.timeperiod.isin([6, 7, 8])]
V["V_veq"] = V[CLS].sum(1)
out = []
for p in (6, 7, 8):
    L, on = [], False
    with op(f"network_p{p}.txt") as f:
        for line in f:
            if line.startswith("t links"):
                on = True; continue
            if on and line.startswith("a"):
                s = line.split()
                L.append((int(s[1]), int(s[2]), float(s[3]), float(s[6]), int(s[7]), float(s[8]), float(s[9]), float(s[10])))
    L = pd.DataFrame(L, columns=["i_node", "j_node", "length_mi", "lanes", "vdf", "ul1", "ul2", "ul3"])
    A = pd.read_csv(op(f"attribs_p{p}.txt"), sep=r"\s+")[["i_node", "j_node", "@speed", "@emcap", "@vadt", "timau"]]
    d = L.merge(A, on=["i_node", "j_node"])
    d["mpoc_id"] = d.i_node.astype(str) + "-" + d.j_node.astype(str)
    d = d[d.mpoc_id.isin(ids)].merge(V[V.timeperiod == p][["mpoc_id"] + CLS + ["V_veq"]], on="mpoc_id")
    d.insert(0, "timeperiod", p)
    out.append(d)
d = pd.concat(out).rename(columns={"@vadt": "V_veh", "@speed": "posted_speed_mph", "@emcap": "emcap_vphpl"})
d["speed_mph"] = 60 * d.length_mi / d.timau
d["timau_recalc"] = link_time(d.vdf, d.V_veq, d.ul1, d.ul2, d.ul3, d.length_mi)
d["recalc_rel_diff"] = d.timau_recalc / d.timau - 1
d.round(6).to_csv(os.path.join(INP, "05_network_mpoc_pm", "mpoc_p6_p7_p8_I55SB.csv"), index=False)
print(d[["timeperiod", "mpoc_id", "vdf", "lanes", "length_mi", "ul1", "ul2", "V_veq", "timau", "speed_mph", "recalc_rel_diff"]].round(3).to_string())
