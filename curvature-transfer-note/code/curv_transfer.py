"""Facts transfer between LLMs under a rotation (Plato's Key). Does curvature transfer too?

  modal run curv_transfer.py --smoke          # tiny end-to-end check
  modal run curv_transfer.py                  # full run on the default pair

Curvature = activation-space Fisher G_l = E[g g^T], g = d(log p(y_hat | x)) / d(residual at layer l),
with y_hat sampled from the model. If z_B = mu_B + s R (z_A - mu_A), then G_B should equal R G_A R^T / s^2.
"""
import json
import modal

app = modal.App("curvature-transfer")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.15.0", "transformers==5.27.0", "datasets==5.2.0", "accelerate==1.16.0",
                    "numpy", "scipy", "pillow")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
vol = modal.Volume.from_name("curvature-transfer", create_if_missing=True)


@app.function(image=image, gpu="H100", timeout=900, volumes={"/vol": vol})
def probe(name: str):
    """Print what the script assumes about a model: class, layer path, hidden states, hook output, offsets."""
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("transformers", transformers.__version__, "torch", torch.__version__)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to("cuda").eval()
    print(type(model).__name__, "params", sum(p.numel() for p in model.parameters()) / 1e9)
    for n, m in model.named_modules():
        if n.count(".") <= 2 and not n.split(".")[-1].isdigit():
            print("  ", n, type(m).__name__, len(m) if isinstance(m, torch.nn.ModuleList) else "")
    enc = tok(["The capital of France is", "Hi"], return_tensors="pt", padding=True, return_offsets_mapping=True)
    print("ids", enc["input_ids"].tolist(), "offsets", enc["offset_mapping"].tolist(), "pad", tok.pad_token, tok.padding_side)
    enc.pop("offset_mapping")
    seen = []
    layers = [m for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == model.config.num_hidden_layers][0]
    hk = layers[3].register_forward_hook(lambda m, i, o: seen.append((type(o).__name__, (o[0] if isinstance(o, tuple) else o).detach())))
    emb = model.get_input_embeddings()(enc["input_ids"].cuda()).detach().requires_grad_(True)
    out = model(inputs_embeds=emb, attention_mask=enc["attention_mask"].cuda(), output_hidden_states=True)
    hk.remove()
    hs = out.hidden_states
    print("hidden_states", len(hs), hs[4].shape, "hook out", seen[0][0], "hook==hs[4]", torch.equal(seen[0][1], hs[4]))
    hs[4].retain_grad(); out.logits[:, -1].logsumexp(-1).sum().backward()
    print("grad ok", hs[4].grad.norm().item(), "next:", tok.decode(out.logits[0, -1].argmax()))


@app.function(image=image, gpu="H100", memory=48000, timeout=3 * 3600, volumes={"/vol": vol})
def run(donor: str, recipient: str, n_facts: int, n_chunks: int, n_heldout: int, seed: int, tag: str, grad_test: bool = False):
    import hashlib, math, random, time
    import numpy as np, torch, torch.nn.functional as F
    from datasets import load_dataset
    from scipy.stats import spearmanr
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    dev, T, K = "cuda", 128, 8
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

    # ---------- data ----------
    cf = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=seed)
    cf = cf.select(range(min(n_facts, len(cf))))
    facts = []
    for r in cf:
        subj, prompt = r["subject"].strip(), r["prompt"]
        end = prompt.rfind(subj)
        if end < 0:
            continue
        h = int(hashlib.md5(subj.encode()).hexdigest(), 16) % 100
        facts.append(dict(prompt=prompt, end=end + len(subj), ans=" " + r["target_true"].strip(), rel=r["relation_id"],
                          split="train" if h < 70 else "val" if h < 85 else "test"))
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    paras = [x["text"].strip()[:700] for x in wt if len(x["text"]) > 250 and not x["text"].lstrip().startswith("=")]
    random.shuffle(paras)
    chunks, held = paras[:n_chunks], paras[n_chunks:n_chunks + n_heldout]
    log(f"{len(facts)} facts, {len(chunks)} curvature chunks, {len(held)} held-out chunks")

    # ---------- model helpers ----------
    def load(name):
        tok = AutoTokenizer.from_pretrained(name)
        tok.pad_token = tok.pad_token or tok.eos_token
        tok.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        L = model.config.num_hidden_layers
        cand = sorted({int(round(f * L)) for f in np.linspace(0.1, 0.65, 9)})  # indices into hidden_states
        return tok, model, cand

    def hooked(model, layer, fn):
        def hook(_, __, out):
            if isinstance(out, tuple):
                return (fn(out[0]),) + tuple(out[1:])
            return fn(out)
        return model.model.layers[layer - 1].register_forward_hook(hook)

    def batches(n, bs):
        return [range(i, min(i + bs, n)) for i in range(0, n, bs)]

    @torch.no_grad()
    def fact_pass(tok, model, cand, bs=128):
        """Per fact: last-subject-token index, first answer token, whether recalled, keys at cand layers."""
        n, d = len(facts), model.config.hidden_size
        idx, pred = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
        keys = torch.zeros(n, len(cand), d, dtype=torch.float16)
        for b in batches(n, bs):
            enc = tok([facts[i]["prompt"] for i in b], return_tensors="pt", padding=True, return_offsets_mapping=True)
            off, mask = enc.pop("offset_mapping"), enc["attention_mask"]
            ends = torch.tensor([facts[i]["end"] for i in b])[:, None]
            inside = (off[..., 0] < ends) & (off[..., 1] > off[..., 0]) & mask.bool()
            pos = (inside * torch.arange(mask.shape[1])).max(1).values
            out = model(**enc.to(dev), output_hidden_states=True)
            rows = torch.arange(len(b), device=dev)
            pred[list(b)] = out.logits[rows, mask.sum(1).to(dev) - 1].argmax(-1).cpu()
            idx[list(b)] = pos
            for j, l in enumerate(cand):
                keys[list(b), j] = out.hidden_states[l][rows, pos.to(dev)].half().cpu()
        ans = torch.tensor([tok(f["ans"], add_special_tokens=False).input_ids[0] for f in facts])
        return idx, ans, pred == ans, keys

    @torch.no_grad()
    def patched_pred(tok, model, layer, fact_ids, idx, vecs, bs=256):
        """Recipient reads fact_ids' prompts with vecs written at the last subject token of `layer`."""
        preds = []
        for b in batches(len(fact_ids), bs):
            enc = tok([facts[fact_ids[i]]["prompt"] for i in b], return_tensors="pt", padding=True).to(dev)
            rows, pos, v = torch.arange(len(b), device=dev), idx[[fact_ids[i] for i in b]].to(dev), vecs[list(b)].to(dev)
            def fn(h):
                h[rows, pos] = v.to(h.dtype)
                return h
            hk = hooked(model, layer, fn)
            logits = model(**enc).logits
            hk.remove()
            preds.append(logits[rows, enc["attention_mask"].sum(1) - 1].argmax(-1).cpu())
        return torch.cat(preds)

    def token_spans(tok, text):
        """{(prev_end_char, end_char): position} for every real token after position 0."""
        off = tok(text, truncation=True, max_length=T, return_offsets_mapping=True)["offset_mapping"]
        spans, prev = {}, 0
        for t, (s, e) in enumerate(off):
            if e > s:
                if t >= 1:
                    spans[(prev, e)] = t
                prev = e
        return spans

    def curv_pass(tok, model, cand, sel):
        """Fisher G, activation second moment/mean at cand layers, plus activations at aligned positions `sel`."""
        d, nl = model.config.hidden_size, len(cand)
        bs = 16 if sum(p.numel() for p in model.parameters()) < 4e9 else 4   # backward on a 9B at 16 runs out of 80 GB
        G = torch.zeros(nl, d, d, dtype=torch.float64, device=dev)
        S2, S1, n = torch.zeros_like(G), torch.zeros(nl, d, dtype=torch.float64, device=dev), 0
        acts = torch.zeros(len(chunks), K, nl, d, dtype=torch.float16)
        for b in batches(len(chunks), bs):
            enc = tok([chunks[i] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=T).to(dev)
            emb = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
            out = model(inputs_embeds=emb, attention_mask=enc["attention_mask"], output_hidden_states=True)
            hs = [out.hidden_states[l] for l in cand]
            for h in hs:
                h.retain_grad()
            m = enc["attention_mask"].bool()
            m[:, 0] = False
            logits = out.logits[m].float()
            y = torch.multinomial(F.softmax(logits.detach(), -1), 1).squeeze(1)
            F.cross_entropy(logits, y, reduction="sum").backward()
            s = sel[list(b)].to(dev)
            rows = torch.arange(len(b), device=dev)[:, None].expand_as(s)
            for j, h in enumerate(hs):
                g, a = h.grad[m].double(), h.detach()[m].double()
                G[j] += g.T @ g; S2[j] += a.T @ a; S1[j] += a.sum(0)
                acts[list(b), :, j] = h.detach()[rows, s.clamp(min=0)].half().cpu()
            n += int(m.sum())
        mu = S1 / n
        return (G / n).cpu(), (S2 / n - mu[:, :, None] * mu[:, None, :]).cpu(), n, acts

    def grad_pass(tok, model, cand, sel, bs=16):
        """Gradient of the text's log-likelihood w.r.t. the residual at aligned positions `sel` (pairs across models)."""
        out_g = torch.zeros(len(chunks), K, len(cand), model.config.hidden_size, dtype=torch.float32)
        for b in batches(len(chunks), bs):
            enc = tok([chunks[i] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=T).to(dev)
            emb = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
            out = model(inputs_embeds=emb, attention_mask=enc["attention_mask"], output_hidden_states=True)
            hs = [out.hidden_states[l] for l in cand]
            for h in hs:
                h.retain_grad()
            m = enc["attention_mask"][:, 1:].bool()
            F.cross_entropy(out.logits[:, :-1][m].float(), enc["input_ids"][:, 1:][m], reduction="sum").backward()
            s = sel[list(b)].to(dev)
            rows = torch.arange(len(b), device=dev)[:, None].expand_as(s)
            for j, h in enumerate(hs):
                out_g[list(b), :, j] = h.grad[rows, s.clamp(min=0)].float().cpu()
        return out_g

    def procrustes(ZA, ZB):
        ZA, ZB = ZA.double().to(dev), ZB.double().to(dev)
        muA, muB = ZA.mean(0), ZB.mean(0)
        A, B = ZA - muA, ZB - muB
        U, _, Vh = torch.linalg.svd(B.T @ A, full_matrices=False)
        return dict(R=U @ Vh, s=(B.norm() / A.norm()).item(), muA=muA, muB=muB)

    def random_map(m):
        dB, dA = m["R"].shape
        Q = torch.linalg.qr(torch.randn(max(dA, dB), min(dA, dB), dtype=torch.float64, device=dev)).Q
        return dict(m, R=Q.T if dB <= dA else Q)

    def apply(m, zA):
        return (m["muB"] + m["s"] * (zA.double().to(dev) - m["muA"]) @ m["R"].T).float()

    def unit(V):  # columns
        return V / V.norm(dim=0, keepdim=True).clamp(min=1e-12)

    def geom(m, eA, UA, GB, eB):
        """How well the donor's curvature basis, pushed through m['R'], describes the recipient's Fisher."""
        V = unit(m["R"] @ UA)                                  # dB x dA, donor eigvecs in recipient space
        q = ((GB @ V) * V).sum(0)                              # recipient curvature along each of them
        res = dict(spearman=float(spearmanr(eA.cpu().numpy(), q.cpu().numpy()).statistic),
                   trace_ratio=float(GB.trace() / (m["R"] @ (UA * eA) @ UA.T @ m["R"].T).trace()),
                   pred_trace_ratio=1 / m["s"] ** 2)
        for k in (4, 16, 64):
            Q = torch.linalg.qr(m["R"] @ UA[:, :k]).Q
            res[f"captured_top{k}"] = float((Q.T @ GB @ Q).trace() / eB[:k].sum())
        return res

    def eig(G):
        e, U = torch.linalg.eigh(G.to(dev))
        return e.flip(0).clamp(min=0), U.flip(1)

    # ---------- alignment of token positions on shared text (needs only tokenizers) ----------
    tokA, tokB = AutoTokenizer.from_pretrained(donor), AutoTokenizer.from_pretrained(recipient)
    selA, selB = torch.full((len(chunks), K), -1), torch.full((len(chunks), K), -1)
    for i, c in enumerate(chunks):
        sa, sb = token_spans(tokA, c), token_spans(tokB, c)
        common = random.sample(sorted(set(sa) & set(sb)), min(K, len(set(sa) & set(sb))))
        for k, sp in enumerate(common):
            selA[i, k], selB[i, k] = sa[sp], sb[sp]
    pair_mask = selA >= 0
    log(f"{int(pair_mask.sum())} aligned token pairs")

    # ---------- donor ----------
    tok, model, candA = load(donor)
    idxA, _, recA, keysA = fact_pass(tok, model, candA)
    GA, CA, nA, actsA = curv_pass(tok, model, candA, selA)
    gradsA = grad_pass(tok, model, candA, selA) if grad_test else None
    del model; torch.cuda.empty_cache()
    log(f"donor done: recall {recA.float().mean():.3f}, layers {candA}, {nA} positions")

    # ---------- recipient ----------
    tok, model, candB = load(recipient)
    idxB, ansB, recB, keysB = fact_pass(tok, model, candB)
    GB, CB, nB, actsB = curv_pass(tok, model, candB, selB)
    gradsB = grad_pass(tok, model, candB, selB) if grad_test else None
    log(f"recipient done: recall {recB.float().mean():.3f}, layers {candB}, {nB} positions")

    # ---------- fact transfer (Plato's Key) ----------
    ok = (idxA > 0) & (idxB > 0)                       # position 0 carries outlier-norm states
    split = np.array([f["split"] for f in facts])
    train = torch.tensor(split == "train") & ok
    def swap_pairs(name, n_max):
        """(i, j): donor fact i's key goes into recipient prompt j; same relation, different answer."""
        pool = [i for i in range(len(facts)) if split[i] == name and ok[i] and recA[i] and recB[i]]
        by_rel = {}
        for i in pool:
            by_rel.setdefault(facts[i]["rel"], []).append(i)
        out = []
        for j in pool:
            c = [i for i in by_rel[facts[j]["rel"]] if ansB[i] != ansB[j]]
            if c:
                out.append((random.choice(c), j))
        random.shuffle(out)
        return out[:n_max]
    def transfer_acc(pairs, layerB, vecs, detail=False):
        i, j = [p[0] for p in pairs], [p[1] for p in pairs]
        hit = patched_pred(tok, model, layerB, j, idxB, vecs) == ansB[i]
        return float(hit.float().mean()) if not detail else hit.tolist()

    val, test = swap_pairs("val", 400), swap_pairs("test", 1500)
    log(f"{int(train.sum())} train facts, {len(val)} val pairs, {len(test)} test pairs")
    grid = np.zeros((len(candA), len(candB)))
    for a in range(len(candA)):
        for b in range(len(candB)):
            m = procrustes(keysA[train, a], keysB[train, b])
            grid[a, b] = transfer_acc(val, candB[b], apply(m, keysA[[p[0] for p in val], a]))
    a, b = np.unravel_index(grid.argmax(), grid.shape)
    lA, lB = candA[a], candB[b]
    log(f"best layers: donor {lA}, recipient {lB}, val acc {grid[a, b]:.3f}")

    ti = [p[0] for p in test]
    m_fact = procrustes(keysA[train, a], keysB[train, b])
    m_gen = procrustes(actsA[:, :, a][pair_mask], actsB[:, :, b][pair_mask])
    perm = torch.randperm(int(train.sum()))
    m_shuf = procrustes(keysA[train, a][perm], keysB[train, b])
    m_rand = random_map(m_fact)
    facts_res = dict(
        layers=dict(donor=lA, recipient=lB, val_grid=grid.tolist(), candA=candA, candB=candB),
        n_test=len(test), recall=dict(donor=float(recA.float().mean()), recipient=float(recB.float().mean())),
        transfer=transfer_acc(test, lB, apply(m_fact, keysA[ti, a])),
        transfer_generic_text_map=transfer_acc(test, lB, apply(m_gen, keysA[ti, a])),
        self_swap=transfer_acc(test, lB, keysB[ti, b].float()),
        control_random_rotation=transfer_acc(test, lB, apply(m_rand, keysA[ti, a])),
        control_shuffled_fit=transfer_acc(test, lB, apply(m_shuf, keysA[ti, a])),
        scale=dict(fact_map=m_fact["s"], generic_map=m_gen["s"]),
        test_detail=dict(rel=[facts[i]["rel"] for i in ti], donor_fact=ti, recipient_fact=[p[1] for p in test],
                         hit=transfer_acc(test, lB, apply(m_fact, keysA[ti, a]), detail=True)),
    )
    log("facts:", json.dumps({k: v for k, v in facts_res.items() if k not in ("layers", "test_detail")}))

    # ---------- curvature: geometry ----------
    eigA, eigB = [eig(G) for G in GA], [eig(G) for G in GB]
    eA, UA = eigA[a]; eB, UB = eigB[b]; GBl = GB[b].to(dev)
    geo = dict(
        fact_map=geom(m_fact, eA, UA, GBl, eB), generic_map=geom(m_gen, eA, UA, GBl, eB),
        random_rotation=geom(random_map(m_gen), eA, UA, GBl, eB),
        shuffled_fit=geom(m_shuf, eA, UA, GBl, eB),
    )
    # is "curvature" just "variance"? overlap of the recipient's own top-k Fisher and top-k PCA subspaces
    _, UC = eig(CB[b])
    geo["recipient_fisher_vs_pca_overlap"] = {k: float((UB[:, :k].T @ UC[:, :k]).pow(2).sum() / k) for k in (4, 16, 64)}
    # layer x layer: generic-text map fit per pair, Spearman between donor eigenvalue and recipient curvature
    heat = np.zeros((len(candA), len(candB))); heat_rand = np.zeros_like(heat)
    for i in range(len(candA)):
        for j in range(len(candB)):
            m = procrustes(actsA[:, :, i][pair_mask], actsB[:, :, j][pair_mask])
            heat[i, j] = geom(m, *eigA[i], GB[j].to(dev), eigB[j][0])["spearman"]
            heat_rand[i, j] = geom(random_map(m), *eigA[i], GB[j].to(dev), eigB[j][0])["spearman"]
    geo["layer_grid_spearman_generic_map"] = heat.tolist(); geo["layer_grid_spearman_random"] = heat_rand.tolist()
    log("geometry:", json.dumps({k: geo[k] for k in ("fact_map", "generic_map", "random_rotation")}))

    # ---------- a rotation fitted on gradients instead of activations ----------
    grad_res, m_grad = None, None
    if grad_test:
        tr = torch.zeros_like(pair_mask); tr[: int(0.67 * len(chunks))] = True
        gA, gB = gradsA[:, :, a], gradsB[:, :, b]
        m_grad = procrustes(gA[pair_mask & tr], gB[pair_mask & tr])
        tA, tB = gA[pair_mask & ~tr].double().to(dev), gB[pair_mask & ~tr].double().to(dev)
        cosm = lambda R: float(F.cosine_similarity(tA @ R.T, tB, dim=1).mean())
        grad_res = dict(n_train=int((pair_mask & tr).sum()), n_test=len(tA), scale=m_grad["s"],
                        heldout_gradient_cosine=dict(gradient_map=cosm(m_grad["R"]), generic_map=cosm(m_gen["R"]),
                                                     fact_map=cosm(m_fact["R"]), random_rotation=cosm(m_rand["R"])),
                        geometry=geom(m_grad, eA, UA, GBl, eB),
                        rotation_agreement_with_generic_map=float((m_grad["R"] * m_gen["R"]).sum() / min(m_gen["R"].shape)))
        log("gradient map:", json.dumps(grad_res))

    # ---------- curvature: function (nudge the recipient, measure output KL on held-out text) ----------
    dA, dB = UA.shape[0], UB.shape[0]
    ranksA = sorted({int(r) - 1 for r in np.geomspace(1, dA, 32)})
    ranksB = sorted({int(r) - 1 for r in np.geomspace(1, dB, 32)})
    cA, PA = eig(CA[a]); cB, PB = eig(CB[b])
    sets = dict(
        donor_via_fact_map=unit(m_fact["R"] @ UA[:, ranksA]), donor_via_generic_map=unit(m_gen["R"] @ UA[:, ranksA]),
        donor_via_random_rotation=unit(m_rand["R"] @ UA[:, ranksA]),
        recipient_own=UB[:, ranksB], random=unit(torch.randn(dB, 16, dtype=torch.float64, device=dev)),
        donor_pca_via_generic_map=unit(m_gen["R"] @ PA[:, ranksA]), recipient_own_pca=PB[:, ranksB],
    )
    if grad_test:   # small test: fewer direction sets, one nudge size
        sets = {k: sets[k] for k in ("donor_via_generic_map", "recipient_own", "random", "donor_pca_via_generic_map",
                                     "donor_via_random_rotation")}
        sets["donor_via_gradient_map"] = unit(m_grad["R"] @ UA[:, ranksA])
        sets["donor_pca_via_gradient_map"] = unit(m_grad["R"] @ PA[:, ranksA])
    ref_eig = dict(donor_via_fact_map=eA[ranksA], donor_via_generic_map=eA[ranksA], donor_via_random_rotation=eA[ranksA],
                   recipient_own=eB[ranksB], donor_pca_via_generic_map=cA[ranksA], recipient_own_pca=cB[ranksB],
                   donor_via_gradient_map=eA[ranksA], donor_pca_via_gradient_map=cA[ranksA])
    rms = math.sqrt(float(CB[b].trace()))
    eps_list = [0.3] if grad_test else [0.3, 1.0]

    @torch.no_grad()
    def kl_test(dirs, eps, bs=32, Tk=64):
        """Mean over chunks of total downstream KL when one random position is moved by +-eps*rms*v."""
        tot = torch.zeros(dirs.shape[1], dtype=torch.float64)
        gen = torch.Generator().manual_seed(seed)
        for bt in batches(len(held), bs):
            enc = tok([held[i] for i in bt], return_tensors="pt", padding=True, truncation=True, max_length=Tk).to(dev)
            mask = enc["attention_mask"].bool()
            lens = mask.sum(1).cpu()
            pos = torch.stack([torch.randint(1, int(n), (1,), generator=gen)[0] for n in lens]).to(dev)
            rows = torch.arange(len(bt), device=dev)
            after = mask & (torch.arange(mask.shape[1], device=dev)[None] >= pos[:, None])
            lp0 = F.log_softmax(model(**enc).logits.float(), -1)
            p0 = lp0.exp()
            for k in range(dirs.shape[1]):
                for sign in (1.0, -1.0):
                    delta = (sign * eps * rms * dirs[:, k]).float()
                    def fn(h):
                        h[rows, pos] += delta.to(h.dtype)
                        return h
                    hk = hooked(model, lB, fn)
                    lp = F.log_softmax(model(**enc).logits.float(), -1)
                    hk.remove()
                    kl = (p0 * (lp0 - lp)).sum(-1)
                    tot[k] += float((kl * after).sum()) / 2
        return tot / len(held)

    func = dict(ranks_donor=ranksA, ranks_recipient=ranksB, rms=rms, eps=eps_list,
                eig_donor=eA[ranksA].tolist(), eig_recipient=eB[ranksB].tolist(), kl={}, summary={},
                quad={n: ((GBl @ d) * d).sum(0).tolist() for n, d in sets.items()})
    for eps in eps_list:
        for name, dirs in sets.items():
            kl = kl_test(dirs, eps)
            func["kl"][f"{name}@{eps}"] = kl.tolist()
            s = dict(mean_kl=float(kl.mean()))
            if name in ref_eig:
                s.update(spearman_eig_vs_kl=float(spearmanr(ref_eig[name].cpu().numpy(), kl.numpy()).statistic),
                         top8_mean=float(kl[:8].mean()), bottom8_mean=float(kl[-8:].mean()))
            func["summary"][f"{name}@{eps}"] = s
            log(f"KL {name}@{eps}:", json.dumps(s))

    res = dict(config=dict(donor=donor, recipient=recipient, n_facts=n_facts, n_chunks=n_chunks, n_heldout=n_heldout,
                           seed=seed, fisher_positions=dict(donor=nA, recipient=nB), aligned_pairs=int(pair_mask.sum())),
               facts=facts_res, geometry=geo, function=func, gradient_map=grad_res, minutes=(time.time() - t0) / 60)
    out = f"/vol/results/{tag}"
    import os
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/results.json", "w"))
    torch.save(dict(GA=GA[a], GB=GB[b], CA=CA[a], CB=CB[b], R_fact=m_fact["R"].cpu(), R_gen=m_gen["R"].cpu()), f"{out}/tensors.pt")
    vol.commit()
    return res


Q35, SMOL = "Qwen/Qwen3.5-", "HuggingFaceTB/SmolLM2-1.7B"
NIGHT_JOBS = [  # most important first; one H100 at a time
    (Q35 + "0.8B-Base", Q35 + "9B-Base", 0), ("Qwen/Qwen2.5-7B", Q35 + "9B-Base", 0),
    (SMOL, Q35 + "2B-Base", 1), (SMOL, Q35 + "2B-Base", 2),
    ("Qwen/Qwen2.5-1.5B", Q35 + "2B-Base", 0), (SMOL, "Qwen/Qwen2.5-1.5B", 0), (Q35 + "2B-Base", SMOL, 0),
    (Q35 + "2B-Base", Q35 + "9B-Base", 0), ("Qwen/Qwen2.5-7B", Q35 + "9B-Base", 1),
]


@app.function(image=image, timeout=20 * 3600, volumes={"/vol": vol})
def orchestrate(max_hours: float = 9.0, reverse: bool = False, jobs: list = None, grad_test: bool = False):
    """Runs NIGHT_JOBS one after another from the cloud, so no laptop is needed. Skips finished jobs."""
    import os, time
    t0, status = time.time(), {}
    jobs = jobs or NIGHT_JOBS
    for donor, recipient, seed in (jobs[::-1] if reverse else jobs):
        tag = f"{donor.split('/')[-1]}__{recipient.split('/')[-1]}__s{seed}" + ("__grad" if grad_test else "")
        vol.reload()
        if os.path.exists(f"/vol/results/{tag}/results.json"):
            status[tag] = "already done"
        elif os.path.exists(f"/vol/results/{tag}/claimed"):   # the other worker has it (or it failed there)
            status[tag] = "claimed by other worker"
        elif (time.time() - t0) / 3600 > max_hours:
            status[tag] = "skipped: time cap reached"
        else:
            os.makedirs(f"/vol/results/{tag}", exist_ok=True)
            open(f"/vol/results/{tag}/claimed", "w").write(str(reverse))
            vol.commit()
            try:
                status[tag] = f"done in {run.remote(donor, recipient, 22000, 1500, 128, seed, tag, grad_test)['minutes']:.0f} min"
            except Exception as e:
                status[tag] = "FAILED " + repr(e)[:400]
        print(tag, status[tag], flush=True)
        vol.reload()
        os.makedirs("/vol/results", exist_ok=True)
        json.dump(dict(status=status, hours=(time.time() - t0) / 3600),
                  open(f"/vol/results/_status_{'b' if reverse else 'a'}.json", "w"), indent=1)
        vol.commit()
    return status


@app.local_entrypoint()
def sweep():
    """Runs one job at a time on a single H100."""
    Q = "Qwen/Qwen3.5-"
    jobs = [(Q + "0.8B-Base", Q + "2B-Base", 0), (Q + "0.8B-Base", Q + "2B-Base", 1), (Q + "0.8B-Base", Q + "2B-Base", 2),
            ("HuggingFaceTB/SmolLM2-1.7B", Q + "2B-Base", 0), (Q + "0.8B-Base", Q + "9B-Base", 0),
            ("Qwen/Qwen2.5-7B", Q + "9B-Base", 0)]
    for donor, recipient, seed in jobs:
        tag = f"{donor.split('/')[-1]}__{recipient.split('/')[-1]}__s{seed}"
        try:
            res = run.remote(donor, recipient, 22000, 1500, 128, seed, tag)
            json.dump(res, open(f"results/{tag}.json", "w"), indent=1)
            print("DONE", tag, round(res["minutes"], 1), "min")
        except Exception as e:
            print("FAILED", tag, repr(e)[:500])


@app.local_entrypoint()
def check(name: str = "Qwen/Qwen3.5-0.8B-Base"):
    probe.remote(name)


@app.local_entrypoint()
def main(donor: str = "Qwen/Qwen3.5-0.8B-Base", recipient: str = "Qwen/Qwen3.5-2B-Base", n_facts: int = 22000,
         n_chunks: int = 1500, n_heldout: int = 128, seed: int = 0, smoke: bool = False, grad: bool = False):
    if smoke:
        donor, recipient, n_facts, n_chunks, n_heldout = "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen3.5-0.8B-Base", 3000, 160, 32
    tag = f"{donor.split('/')[-1]}__{recipient.split('/')[-1]}__s{seed}" + ("__smoke" if smoke else "") + ("__grad" if grad else "")
    res = run.remote(donor, recipient, n_facts, n_chunks, n_heldout, seed, tag, grad)
    path = f"results/{tag}.json"
    json.dump(res, open(path, "w"), indent=1)
    print("saved", path)
    print(json.dumps(dict(facts={k: v for k, v in res["facts"].items() if k not in ("layers", "test_detail")},
                          geometry={k: res["geometry"][k] for k in ("fact_map", "generic_map", "random_rotation", "shuffled_fit")},
                          function=res["function"]["summary"], minutes=res["minutes"]), indent=1))
