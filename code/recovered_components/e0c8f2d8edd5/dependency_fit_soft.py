def fit_soft(sur, opt, X, Y, arch="cnn", epochs=1, bs=64):
    sur.train()
    for _ in range(epochs):
        o = torch.randperm(len(X), device=X.device)
        for i in range(0, len(X), bs):
            j = o[i:i+bs]; loss = -(Y[j] * F.log_softmax(sur(prep(X[j], arch)).float(), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
