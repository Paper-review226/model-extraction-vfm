
@torch.no_grad()
def offline_vit_surrogate_predictions(
    surrogate,
    images,
    batch_size=256
):
    surrogate.eval()

    outputs = []

    for i in range(0, len(images), batch_size):

        x = prep(
            images[i:i + batch_size],
            "vit"
        )

        logits = surrogate(x)

        probabilities = F.softmax(
            logits.float(),
            dim=1
        )

        outputs.append(
            probabilities.cpu()
        )

    return torch.cat(
        outputs,
        dim=0
    ).numpy()
