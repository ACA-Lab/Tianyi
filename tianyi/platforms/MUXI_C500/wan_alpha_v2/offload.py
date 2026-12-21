"""Keep half of the Wan-Alpha v2 transformer resident on one C500."""


def place_transformer(model, device):
    def load(block, inputs):
        block.to(device)

    def unload(block, inputs, output):
        block.cpu()

    for name, child in model.named_children():
        if name != "blocks":
            child.to(device)
    for index, block in enumerate(model.blocks):
        if index < 20:
            block.to(device)
        else:
            block.register_forward_pre_hook(load)
            block.register_forward_hook(unload)
