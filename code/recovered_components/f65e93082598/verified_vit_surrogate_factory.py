
def build_verified_vit_surrogate(n):
    model = timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        num_classes=0
    )

    state = torch.load(
        backbone_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model.reset_classifier(n)

    for parameter in model.parameters():
        parameter.requires_grad_(True)

    return model.to(device)
