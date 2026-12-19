"""Check that every number in results/*.csv appears in the output of the notebook cell named in its source_cell column.
Usage: python scripts/verify_results.py [notebooks/LightCDC_v11_architecture_comparison.ipynb]"""
import csv, json, sys, glob, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "notebooks", "LightCDC_v11_architecture_comparison.ipynb")
nb = json.load(open(nb_path, encoding="utf-8"))
def out(i):
    return "".join("".join(o.get("text") or o.get("data", {}).get("text/plain", "")) for o in nb["cells"][i].get("outputs", []))
def forms(v):
    try: x = float(v)
    except ValueError: return {v}
    return {v, f"{x:.2f}", f"{x:.1f}", f"{x:g}", f"{int(x)}" if x == int(x) else v, f"{x:,.0f}" if x == int(x) else v}
checked = missing = 0
for fn in sorted(glob.glob(os.path.join(ROOT, "results", "*.csv"))):
    rows = list(csv.DictReader(open(fn, encoding="utf-8")))
    if not rows or "source_cell" not in rows[0]: continue
    for r in rows:
        text = out(int(r["source_cell"]))
        for k, v in r.items():
            if k in ("source_cell", "seed", "model", "protocol", "condition", "audit_set", "group", "learning_rate", "batch_size") or v == "": continue
            checked += 1
            if not any(f in text for f in forms(v)):
                missing += 1; print(f"NOT FOUND  {os.path.basename(fn)}  {k}={v}  (cell {r['source_cell']})")
print(f"{checked} values checked, {missing} not found in the notebook outputs")
sys.exit(1 if missing else 0)
