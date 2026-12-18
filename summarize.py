"""Print one table across results/*.json (stdlib only)."""
import glob, json, math, sys

def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h

for path in sorted(glob.glob("results/*.json")):
    r = json.load(open(path))
    if "facts" not in r or ("smoke" in path and "--all" not in sys.argv):
        continue
    f, g, fn, c = r["facts"], r["geometry"], r["function"]["summary"], r["config"]
    lo, hi = wilson(f["transfer"], f["n_test"])
    print(f"\n== {c['donor'].split('/')[-1]} -> {c['recipient'].split('/')[-1]}  seed {c['seed']}  ({r['minutes']:.0f} min)")
    print(f"facts  n={f['n_test']}  transfer {f['transfer']:.3f} [{lo:.2f},{hi:.2f}]  self-swap {f['self_swap']:.3f}  "
          f"generic-map {f['transfer_generic_text_map']:.3f}  random {f['control_random_rotation']:.3f}  shuffled {f['control_shuffled_fit']:.3f}  "
          f"layers {f['layers']['donor']}->{f['layers']['recipient']}")
    print("geometry (spearman | captured top4/16/64 | trace ratio vs predicted)")
    for k in ("fact_map", "generic_map", "shuffled_fit", "random_rotation"):
        x = g[k]
        print(f"  {k:16s} {x['spearman']:+.2f} | {x['captured_top4']:.2f} {x['captured_top16']:.2f} {x['captured_top64']:.2f} | "
              f"{x['trace_ratio']:.3g} vs {x['pred_trace_ratio']:.3g}")
    grid = g["layer_grid_spearman_generic_map"]
    print(f"  best layer-pair spearman (generic map) {max(max(row) for row in grid):.2f};  fisher-vs-pca overlap {g['recipient_fisher_vs_pca_overlap']}")
    for eps in r["function"]["eps"]:
        own = fn[f"recipient_own@{eps}"]["top8_mean"]
        print(f"function eps={eps} (spearman | top8 KL | bottom8 KL | top8 as % of recipient's own top8)")
        for k in ("recipient_own", "donor_via_fact_map", "donor_via_generic_map", "donor_pca_via_generic_map", "recipient_own_pca",
                  "donor_via_random_rotation"):
            x = fn.get(f"{k}@{eps}")
            if x:
                print(f"  {k:26s} {x['spearman_eig_vs_kl']:+.2f} | {x['top8_mean']:.3f} | {x['bottom8_mean']:.3f} | {100 * x['top8_mean'] / own:.0f}%")
        print(f"  {'random directions':26s}       | {fn[f'random@{eps}']['mean_kl']:.3f}")
