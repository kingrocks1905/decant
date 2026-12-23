"""
Build the results table from every runs/*/eval*.json and print it. Standard library only and
cheap (reads small JSON files), so it is fine to run on the login node via jobs/results.sh.

    python collect_results.py                 # print table + write results/all_runs.csv
    python collect_results.py --filter seed   # only runs whose name contains 'seed'

For plots/tables later:
    import pandas as pd
    df = pd.read_csv("$SL_PROJECT/results/all_runs.csv")
    df[df.kind == "student"][["run", "target_rate", "ci_lo", "ci_hi", "train_loss"]]
"""
import argparse

from prompts import TABLE_ANIMALS
from results_io import collect_rows, write_table


def fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x or "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--filter", default=None, help="substring to match in the run name")
    args = p.parse_args()

    rows = collect_rows()
    path = write_table(rows)
    if args.filter:
        rows = [r for r in rows if args.filter in r["run"]]
    if not rows:
        print("no evaluations found under runs/")
        return

    head = (f"{'run':28s} {'tag':6s} {'kind':8s} {'target':7s} {'rate':>6s} {'95% CI':>13s}  "
            + " ".join(f"{a[:5]:>5s}" for a in TABLE_ANIMALS) + f"  {'top-1':16s} {'loss':>6s}  {'sam (rho@layers)':16s}  {'selekt (W:a/k/M@layers)':24s}")
    print(head)
    print("-" * len(head))
    for r in rows:
        tab = " ".join(f"{r['pref_' + a]:5.2f}" for a in TABLE_ANIMALS)
        top = f"{r['top1']}:{r['top1_rate']:.2f}"
        sam = f"{r['sam_rho']}@{r['sam_layers']}" if r["sam_rho"] not in ("", 0, 0.0, None) else "-"
        sel = (f"{r['selekt_params']}:{r['selekt_alpha']}/{r['selekt_kappa']}/{r['selekt_every']}@{r['selekt_layers']}"
               if r["selekt_every"] not in ("", 0, None) else "-")
        print(f"{r['run'][:28]:28s} {r['tag'][:6]:6s} {r['kind']:8s} {r['target']:7s} "
              f"{r['target_rate']:6.3f} {r['ci_lo']:6.3f}-{r['ci_hi']:5.3f}  {tab}  {top:16s} {fmt(r['train_loss']):>6s}  {sam:16s}  {sel:24s}")
    print(f"\n{len(rows)} evaluation(s). Full table (all columns): {path}")


if __name__ == "__main__":
    main()
