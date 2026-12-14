def run_extraction(B, api, strat, budget, batch, seed, w=None, arch="cnn", split="test", epochs=1, ns=None,
                   stealth="none", return_session=False, surr_lr=None):
    ns = CFG["NOISE_STD"] if ns is None else ns
    seed_everything(seed); t0 = time.time(); n = B["n_classes"]            # seeded PER RUN -> independent of execution order
    sur = build_cnn(n) if arch == "cnn" else build_vit(n)
    opt = torch.optim.Adam(sur.parameters(), lr=surr_lr or (1e-3 if arch == "cnn" else 1e-4))
    avail = torch.ones(len(B["pool_x"]), dtype=torch.bool, device=device); sel, qx, qy = [], [], []; api.n_queries = 0
    for r in range(budget // batch):
        cand = avail.nonzero().squeeze(1)
        picked = STRATS[strat](sur, arch, B, cand, sel, batch * (3 if stealth != "none" else 1), w, ns)
        if stealth != "none": picked = apply_stealth(picked, B["emb"], stealth, batch)
        avail[picked] = False; sel += picked.tolist()
        qx.append(B["fx"](B["pool_x"][picked])); qy.append(api.query_pool(B, picked).to(device))
        fit_soft(sur, opt, torch.cat(qx), torch.cat(qy), arch, epochs)
    queries = api.n_queries                                                # counted BEFORE evaluation (evaluation is free)
    fid, acc = evaluate(sur, arch, api, B, split)
    out = dict(fidelity=fid, acc=acc, queries=queries, seconds=time.time() - t0)
    if return_session: out["sel"] = sel
    return out
