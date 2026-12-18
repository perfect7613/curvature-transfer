"""CPU-only follow-up on saved tensors: is the transferred structure curvature, or just variance?

  modal run analyze.py
"""
import json
import modal

app = modal.App("curvature-transfer-analysis")
image = modal.Image.debian_slim(python_version="3.11").uv_pip_install("torch==2.15.0", "numpy", "scipy")
vol = modal.Volume.from_name("curvature-transfer")


@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol})
def analyze():
    import os, torch
    from scipy.stats import spearmanr
    out = {}
    for tag in sorted(os.listdir("/vol/results")):
        path = f"/vol/results/{tag}/tensors.pt"
        if "smoke" in tag or not os.path.exists(path):
            continue
        t = {k: v.double() for k, v in torch.load(path).items()}
        GA, GB, CA, CB, R = t["GA"], t["GB"], t["CA"], t["CB"], t["R_gen"]
        g = torch.Generator().manual_seed(0)
        dB, dA = R.shape
        Q = torch.linalg.qr(torch.randn(max(dA, dB), min(dA, dB), dtype=torch.float64, generator=g)).Q
        Rr = Q.T if dB <= dA else Q
        eig = lambda M: tuple(x.flip(-1) for x in torch.linalg.eigh(M))
        (eGA, UGA), (eGB, UGB), (eCA, UCA), (eCB, UCB) = eig(GA), eig(GB), eig(CA), eig(CB)
        cos = lambda X, Y: float((X * Y).sum() / (X.norm() * Y.norm()))
        res = dict(matrix_cosine_with_recipient_fisher=dict(
            rotated_donor_fisher=cos(GB, R @ GA @ R.T), rotated_donor_variance=cos(GB, R @ CA @ R.T),
            recipient_own_variance=cos(GB, CB), donor_fisher_random_rotation=cos(GB, Rr @ GA @ Rr.T)))
        cap = {}
        for k in (4, 16, 64, 256):
            f = lambda V: float((torch.linalg.qr(V).Q.T @ GB @ torch.linalg.qr(V).Q).trace() / eGB[:k].sum())
            cap[k] = dict(rotated_donor_fisher=f(R @ UGA[:, :k]), rotated_donor_pca=f(R @ UCA[:, :k]),
                          recipient_own_pca=f(UCB[:, :k]), random_rotation=f(Rr @ UGA[:, :k]),
                          donor_fisher_pca_overlap=float((UGA[:, :k].T @ UCA[:, :k]).pow(2).sum() / k))
        res["captured_recipient_top_fisher"] = cap
        unit = lambda V: V / V.norm(dim=0, keepdim=True)
        quad = lambda V: ((GB @ unit(V)) * unit(V)).sum(0)
        qF, qP = quad(R @ UGA), quad(R @ UCA)
        res["spearman_all_directions"] = dict(donor_fisher_eig_vs_recipient_curv=float(spearmanr(eGA, qF).statistic),
                                              donor_pca_eig_vs_recipient_curv=float(spearmanr(eCA, qP).statistic))
        # does donor curvature say anything beyond donor variance? rank-correlate after removing the variance rank trend
        varA = ((CA @ UGA) * UGA).sum(0)                       # donor variance along each donor Fisher direction
        rk = lambda x: torch.tensor(x).argsort().argsort().double()
        a, b, c = rk(eGA.numpy()), rk(qF.numpy()), rk(varA.numpy())
        resid = lambda y, x: y - (x - x.mean()) * ((y - y.mean()) * (x - x.mean())).sum() / (x - x.mean()).pow(2).sum()
        res["partial_spearman_fisher_given_variance"] = float(spearmanr(resid(a, c), resid(b, c)).statistic)
        res["spearman_donor_fisher_eig_vs_donor_variance"] = float(spearmanr(eGA, varA).statistic)
        out[tag] = res
        print(tag, json.dumps(res), flush=True)
    return out


@app.local_entrypoint()
def main():
    json.dump(analyze.remote(), open("results/analysis.json", "w"), indent=1)
