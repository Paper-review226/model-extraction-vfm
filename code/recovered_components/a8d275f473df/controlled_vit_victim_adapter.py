
import torch
import torch.nn.functional as F

class ControlledViTVictim:

    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def probs(self, x, bs=128):

        self.model.eval()

        outputs = []

        for offset in range(0, len(x), bs):

            batch = x[
                offset:offset + bs
            ].to(self.device)

            batch = F.interpolate(
                batch,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            logits = self.model(batch)

            outputs.append(
                F.softmax(
                    logits.float(),
                    dim=1
                ).cpu()
            )

        return torch.cat(outputs, dim=0)
