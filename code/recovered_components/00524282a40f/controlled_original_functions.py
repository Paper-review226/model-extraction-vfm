def shape_output(p, mode, k=3):
    if mode == 'hard':
        return F.one_hot(p.argmax(1), p.size(1)).float()
    if mode == 'topk':
        v, i = p.topk(k, 1)
        o = torch.zeros_like(p)
        o.scatter_(1, i, v)
        return o
    return p

class VictimAPI:
    """Black-box endpoint. n_queries counts ATTACK queries only. labels() is an uncounted, undefended oracle
    used ONLY to score fidelity (never visible to the attacker)."""

    def __init__(self, victim, mode='soft'):
        self.victim, self.mode, self.n_queries = (victim, mode, 0)

    def query(self, x, k=3):
        self.n_queries += len(x)
        return shape_output(self.victim.probs(x), self.mode, k)

    def query_pool(self, B, idx):
        return self.query(B['pool_x'][idx])

    def labels(self, x):
        return self.victim.probs(x).argmax(1)

def minmax(v):
    return (v - v.min()) / (v.max() - v.min() + 1e-09)

@torch.no_grad()
def _batched(fn, B, cand, bs=512):
    return torch.cat([fn(B['fx'](B['pool_x'][cand[i:i + bs]])) for i in range(0, len(cand), bs)])

def score_entropy(sur, arch, B, cand):
    sur.eval()

    def f(x):
        p = F.softmax(sur(prep(x, arch)).float(), 1)
        return -(p * p.clamp_min(1e-09).log()).sum(1)
    return _batched(f, B, cand)

def score_perturb(sur, arch, B, cand, ns):
    sur.eval()

    def f(x):
        p0 = F.softmax(sur(prep(x, arch)).float(), 1).max(1).values
        p1 = F.softmax(sur(prep(x + ns * torch.randn_like(x), arch)).float(), 1).max(1).values
        return (p0 - p1).abs()
    return _batched(f, B, cand)

def score_diversity(B, cand, sel):
    if len(sel) == 0:
        return torch.zeros(len(cand), device=device)
    return torch.cdist(B['emb'][cand], B['emb'][torch.as_tensor(sel, device=device)]).min(1).values

def s_random(sur, arch, B, cand, sel, k, w, ns):
    return cand[torch.randperm(len(cand), device=cand.device)[:k]]

def s_uncertainty(sur, arch, B, cand, sel, k, w, ns):
    return cand[score_entropy(sur, arch, B, cand).topk(min(k, len(cand))).indices]

def s_diversity(sur, arch, B, cand, sel, k, w, ns):
    if len(sel) == 0:
        return s_random(sur, arch, B, cand, sel, k, w, ns)
    E = B['emb'][cand]
    md = torch.cdist(E, B['emb'][torch.as_tensor(sel, device=device)]).min(1).values
    chosen = []
    for _ in range(min(k, len(cand))):
        j = int(md.argmax())
        chosen.append(j)
        md = torch.minimum(md, torch.cdist(E, E[j:j + 1])[:, 0])
        md[j] = -1
    return cand[torch.tensor(chosen, device=cand.device)]

def s_classbal(sur, arch, B, cand, sel, k, w, ns):
    if len(sel) < 20:
        return s_random(sur, arch, B, cand, sel, k, w, ns)
    sur.eval()

    def pred(ix):
        return torch.cat([sur(prep(B['fx'](B['pool_x'][ix[i:i + 512]]), arch)).argmax(1) for i in range(0, len(ix), 512)])
    with torch.no_grad():
        sp, cp = (pred(torch.as_tensor(sel, device=device)), pred(cand))
    order = torch.bincount(sp, minlength=B['n_classes']).argsort()
    chosen = torch.empty(0, dtype=torch.long, device=cand.device)
    for c in order.tolist():
        if len(chosen) >= k:
            break
        m = cand[cp == c]
        m = m[torch.randperm(len(m), device=m.device)][:k - len(chosen)]
        chosen = torch.cat([chosen, m])
    if len(chosen) < k:
        rest = cand[~torch.isin(cand, chosen)]
        chosen = torch.cat([chosen, rest[torch.randperm(len(rest), device=rest.device)][:k - len(chosen)]])
    return chosen

def s_adaptive(sur, arch, B, cand, sel, k, w, ns):
    """S(x)=aU+bD+gI. Each term is min-max normalised over the CURRENT unqueried pool before combining."""
    a, b, g_ = w
    z = lambda: torch.zeros(len(cand), device=device)
    U = minmax(score_entropy(sur, arch, B, cand)) if a else z()
    D = minmax(score_diversity(B, cand, sel)) if b else z()
    I = minmax(score_perturb(sur, arch, B, cand, ns)) if g_ else z()
    return cand[(a * U + b * D + g_ * I).topk(min(k, len(cand))).indices]
STRATS = dict(random=s_random, class_balanced=s_classbal, uncertainty=s_uncertainty, diversity=s_diversity, adaptive=s_adaptive)

def apply_stealth(idx, emb, level, k, min_d=0.1):
    if level in ('none', 'naive', 'rate-mimicking'):
        return idx[:k]
    chosen = []
    E = emb[idx]
    for j in range(len(idx)):
        if not chosen or torch.cdist(E[j:j + 1], E[torch.tensor(chosen, device=idx.device)]).min() > min_d:
            chosen.append(j)
        if len(chosen) >= k:
            break
    return idx[torch.tensor(chosen, device=idx.device)]

def gaps(n, level, rs, scale=None):
    if level == 'naive':
        return rs.uniform(0.01, 0.05, n)
    if level == 'rate-mimicking':
        return rs.exponential(2.0, n)
    if level == 'stealth-optimized':
        return rs.exponential(2.5, n) + np.clip(rs.normal(0, 0.3, n), 0, None)
    return rs.exponential(scale or 2.0, n)

def fit_soft(sur, opt, X, Y, arch='cnn', epochs=1, bs=64):
    sur.train()
    for _ in range(epochs):
        o = torch.randperm(len(X), device=X.device)
        for i in range(0, len(X), bs):
            j = o[i:i + bs]
            loss = -(Y[j] * F.log_softmax(sur(prep(X[j], arch)).float(), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

@torch.no_grad()
def evaluate(sur, arch, api, B, split):
    sur.eval()
    X, Y = (B[f'{split}_x'], B[f'{split}_y'])
    agree = corr = 0
    for i in range(0, len(X), 256):
        xb = X[i:i + 256]
        s = sur(prep(B['fx'](xb), arch)).argmax(1).cpu()
        agree += (s == api.labels(xb)).sum().item()
        corr += (s == Y[i:i + 256]).sum().item()
    return (agree / len(X), corr / len(X))

def run_extraction(B, api, strat, budget, batch, seed, w=None, arch='cnn', split='test', epochs=1, ns=None, stealth='none', return_session=False, surr_lr=None):
    ns = CFG['NOISE_STD'] if ns is None else ns
    seed_everything(seed)
    t0 = time.time()
    n = B['n_classes']
    sur = build_cnn(n) if arch == 'cnn' else build_vit(n)
    opt = torch.optim.Adam(sur.parameters(), lr=surr_lr or (0.001 if arch == 'cnn' else 0.0001))
    avail = torch.ones(len(B['pool_x']), dtype=torch.bool, device=device)
    sel, qx, qy = ([], [], [])
    api.n_queries = 0
    for r in range(budget // batch):
        cand = avail.nonzero().squeeze(1)
        picked = STRATS[strat](sur, arch, B, cand, sel, batch * (3 if stealth != 'none' else 1), w, ns)
        if stealth != 'none':
            picked = apply_stealth(picked, B['emb'], stealth, batch)
        avail[picked] = False
        sel += picked.tolist()
        qx.append(B['fx'](B['pool_x'][picked]))
        qy.append(api.query_pool(B, picked).to(device))
        fit_soft(sur, opt, torch.cat(qx), torch.cat(qy), arch, epochs)
    queries = api.n_queries
    fid, acc = evaluate(sur, arch, api, B, split)
    out = dict(fidelity=fid, acc=acc, queries=queries, seconds=time.time() - t0)
    if return_session:
        out['sel'] = sel
    return out

def paired(a, b):
    a, b = (np.asarray(a, float), np.asarray(b, float))
    d = a - b
    n = len(d)
    sd = d.std(ddof=1)
    t, p2 = stats.ttest_rel(a, b)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    try:
        pw = stats.wilcoxon(a, b).pvalue
    except Exception:
        pw = float('nan')
    return dict(n=n, mean_a=a.mean(), sd_a=a.std(ddof=1), mean_b=b.mean(), sd_b=b.std(ddof=1), mean_diff=d.mean(), sd_diff=sd, t=t, p_two_sided=p2, p_one_sided_a_gt_b=stats.t.sf(t, n - 1), dz=d.mean() / sd, ci95_diff=(d.mean() - h, d.mean() + h), wilcoxon_p=pw)

def show_paired(label, st):
    rep(f"{label}: n={st['n']} mean_diff={st['mean_diff']:+.4f} (sd_diff {st['sd_diff']:.4f}) t={st['t']:.3f} p_two_sided={st['p_two_sided']:.4f} p_one_sided(A>B)={st['p_one_sided_a_gt_b']:.4f} d_z={st['dz']:.2f} 95%CI_diff=[{st['ci95_diff'][0]:+.4f},{st['ci95_diff'][1]:+.4f}] wilcoxon_p={st['wilcoxon_p']:.4f}")

def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1, run)
    return adj

def cp_ci(k, n, a=0.05):
    return (0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1), 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k))