"""Build the inputs folder of the I-55 SB QVDF test (Dec 2, 2026).

Copies (whole files) or extracts (I-55 SB rows only) the inputs from the project folders into ../inputs/, one subfolder per
kind, and writes ../inputs/MANIFEST_inputs_1202.csv (source path, output path, rows, md5 of source and copy).
Source files are only read. Real source paths and the place-name rules are read from ../_private/local_sources.json (local only). Each source is read until two reads give the same bytes (the synced drive gave short reads).

    python s00_build_inputs_1202.py
"""
import glob, hashlib, io, json, os, re, shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.dirname(HERE)                                   # the test folder
M = os.path.abspath(os.path.join(TEST, "..", "..", "..", ".."))  # project data root
IN = os.path.join(TEST, "inputs")
COR = "I55SB"
# Real source paths and the place-name rules live in _private/local_sources.json (local only, not in the repository).
_CFG = json.load(open(os.path.join(TEST, "_private", "local_sources.json")))
SRC = {k: os.path.join(M, v) for k, v in _CFG["sources"].items()}
RULES = [(re.compile(a), b) for a, b in _CFG["rename"]]


def names(s):
    """Apply the place-name rules to a text or a file name."""
    for r, b in RULES:
        s = r.sub(b, s)
    return s


def rename_file(out):
    """Apply the rules to the content (text files) and the name of a file written into inputs/; return the new path."""
    if out.lower().endswith((".csv", ".md", ".txt")):
        raw = open(out, "rb").read()
        bom = raw.startswith(b"\xef\xbb\xbf")
        open(out, "w", encoding="utf-8-sig" if bom else "utf-8", newline="").write(names(raw.decode("utf-8-sig")))
    new = os.path.join(os.path.dirname(out), names(os.path.basename(out)))
    if new != out:
        os.replace(out, new)
    return new


LOG = []


def stable(p, tries=6):
    last = None
    for _ in range(tries):
        b = open(p, "rb").read()
        h = hashlib.md5(b).hexdigest()
        if h == last:
            return b, h
        last = h
    raise SystemExit(f"unstable read: {p}")


def rel(p):
    return os.path.relpath(p, M).replace("\\", "/")


def copy(key, sub, name=None):
    b, h = stable(SRC[key])
    os.makedirs(os.path.join(IN, sub), exist_ok=True)
    out = os.path.join(IN, sub, name or os.path.basename(SRC[key]))
    open(out, "wb").write(b)
    h2 = hashlib.md5(open(out, "rb").read()).hexdigest()
    assert h2 == h, out
    out = rename_file(out)
    LOG.append(dict(kind="copy (whole file, place names replaced)", source=key, output=os.path.relpath(out, TEST).replace("\\", "/"),
                    rows=b.count(b"\n") - 1, md5_source=h, md5_output=h2))
    return b


def extract(df, key, sub, name, note):
    os.makedirs(os.path.join(IN, sub), exist_ok=True)
    out = os.path.join(IN, sub, name)
    df.to_csv(out, index=False)
    out = rename_file(out)
    LOG.append(dict(kind=f"extract: {note}", source=key, output=os.path.relpath(out, TEST).replace("\\", "/"),
                    rows=len(df), md5_source="", md5_output=hashlib.md5(open(out, "rb").read()).hexdigest()))


def main():
    # 1. corridor TMC inventory (I-55 SB rows)
    inv = pd.read_csv(io.BytesIO(stable(SRC["corridor_tmcs"])[0]))
    tm = inv[inv.corridor_id == COR].sort_values("seq")
    extract(tm, "corridor_tmcs", "02_corridor_tmcs", "C2_corridor_tmcs_I55SB.csv", f"corridor_id == {COR} ({len(tm)} TMCs)")
    tmcs = set(tm.tmc)

    # 2. probe hourly speed of those TMCs, all 2023 dates and hours
    parts = []
    for f in sorted(glob.glob(os.path.join(SRC["speed_parts"], "*.parquet"))):
        b, _ = stable(f)
        d = pd.read_parquet(io.BytesIO(b))
        parts.append(d[d.tmc_code.isin(tmcs)])
    sp = pd.concat(parts).sort_values(["tmc_code", "date", "hour"])
    assert set(sp.tmc_code) <= tmcs
    extract(sp, "speed_parts", "01_probe_speed", "tmc_hourly_I55SB_2023.csv",
            f"tmc_code in the {len(tmcs)} I-55 SB TMCs, from 40 parquet parts ({sp.tmc_code.nunique()} TMCs found)")

    # 3. day list and weather class (whole files, small)
    copy("day_list", "03_days_weather")
    copy("date_class", "03_days_weather")

    # 4. map matching: whole tables + I-55 SB chain TMC -> city link -> MPO C link
    t2l = pd.read_csv(io.BytesIO(copy("tmc_to_link", "04_mapping")))
    copy("corridor_to_link", "04_mapping")
    c2c = pd.read_csv(io.BytesIO(copy("city_to_mpo", "04_mapping")))
    ch = t2l[t2l.tmc.isin(tmcs)].merge(c2c, on="link_id", how="left")
    extract(ch, "tmc_to_link", "04_mapping", "chain_I55SB_tmc_city_mpoc.csv",
            "I-55 SB TMC rows of full_tmc_to_link.csv joined to city_mpoc_match_v2_1124.csv on link_id")

    # 5. MPO C PM-peak network (GMNS export of scen100) and the MPO C volume by vehicle class
    copy("mpo_pm_node", "05_network_mpoc_pm")
    copy("mpo_pm_link", "05_network_mpoc_pm")

    # 6. City C OSM network of the main network runs (node with 135 gate zones; link file of the clear class)
    copy("city_node", "06_network_city_osm")
    copy("city_link", "06_network_city_osm", "link.csv")

    pd.DataFrame(LOG).to_csv(os.path.join(IN, "MANIFEST_inputs_1202.csv"), index=False)   # source = key in local_sources.json
    print(pd.DataFrame(LOG)[["kind", "output", "rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
