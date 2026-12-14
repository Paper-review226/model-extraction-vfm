def evaluate(sur, arch, api, B, split):
    sur.eval(); X, Y = B[f"{split}_x"], B[f"{split}_y"]; agree = corr = 0
    for i in range(0, len(X), 256):
        xb = X[i:i+256]; s = sur(prep(B["fx"](xb), arch)).argmax(1).cpu()
        agree += (s == api.labels(xb)).sum().item(); corr += (s == Y[i:i+256]).sum().item()
    return agree / len(X), corr / len(X)