def make_victim(tag, B, arch, regime, epochs, lr, seed=0):
    """regime: 'linear-probe' (backbone AND BatchNorm statistics frozen, only the head trained) or 'full-finetune'."""
    if arch == "clip": load_clip()
    n = B["n_classes"]
    model = build_cnn(n) if arch == "cnn" else build_vit(n) if arch == "vit" else CLIPLinear(n).to(device)
    fin = (lambda x: prep(x, arch)) if arch in ("cnn","vit") else to_clip_input
    if regime == "linear-probe":
        for nm, p in model.named_parameters(): p.requires_grad = ("fc" in nm) if arch == "cnn" else ("head" in nm)
    params = [p for p in model.parameters() if p.requires_grad]
    path = f"{RUN_DIR}/victim_{tag.replace('/','_')}.pt"
    if os.path.exists(path): model.load_state_dict(torch.load(path, map_location=device))
    else:
        seed_everything(seed); opt = torch.optim.Adam(params, lr=lr); X, Y = B["vic_x"], B["vic_y"]
        for ep in range(epochs):
            model.train() if regime == "full-finetune" else model.eval()
            order = torch.randperm(len(X)); tot = cor = 0
            for i in range(0, len(X), 128):
                idx = order[i:i+128]; x = X[idx]; y = Y[idx].to(device)
                x = torch.where(torch.rand(len(x),1,1,1) < 0.5, x.flip(3), x)      # horizontal flip only
                out = model(fin(B["fx"](x))); loss = F.cross_entropy(out, y)
                opt.zero_grad(); loss.backward(); opt.step()
                cor += (out.argmax(1) == y).sum().item(); tot += len(y)
            print(f"[{tag}] epoch {ep+1}/{epochs} train_acc={cor/tot:.4f}")
        atomic_torch_save(model.state_dict(), path)
    vic = Victim(model, lambda x: fin(B["fx"](x)), tag)
    acc = (vic.probs(B["test_x"]).argmax(1) == B["test_y"]).float().mean().item()
    LEDGER.cached(f"victim_acc|{tag}", lambda: acc, dict(arch=arch, regime=regime, epochs=epochs, lr=lr, split="test"))
    rep(f"VICTIM {tag}: arch={arch} regime={regime} epochs={epochs} lr={lr} | clean TEST accuracy = {acc:.4f}")
    return vic
