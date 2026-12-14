@torch.no_grad()
def offline_surrogate_predictions(
    surrogate, images, batch_size=256
):

    surrogate.eval()

    probabilities = []

    for start in range(
        0, len(images), batch_size
    ):

        x = images[
            start:start + batch_size
        ].to(device)

        p = F.softmax(
            surrogate(x).float(),
            dim=1
        )

        probabilities.append(
            p.cpu().numpy()
        )

    return np.concatenate(probabilities)
