from transformers.modeling_outputs import BaseModelOutput

from tianyi.models.evo_ukiyoe.infer import load_pipeline as load_evo
from tianyi.models.sdxl_merge import load_weights
from tianyi.platforms.Ascend_910B.sdxl import main


def load_unet(source, device):
    return {key: value.to(device) for key, value in load_weights(source).items()}


def token_stream(module, inputs, output):
    # SDXL uses the second encoder's 1280-dimensional projection for pooling.
    return BaseModelOutput(
        last_hidden_state=output.last_hidden_state,
        hidden_states=output.hidden_states,
        attentions=output.attentions,
    )


def load_pipeline(config, device):
    pipe = load_evo(config, device, load_unet=load_unet)
    pipe.text_encoder.register_forward_hook(token_stream)
    return pipe


if __name__ == "__main__":
    main("evo_ukiyoe", load_pipeline)
