"""Match AltDiffusion's GELU activation on Ascend 910B."""

from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaIntermediate

from tianyi.platforms.Ascend_910B.sdxl import gelu, use_exact_geglu
from tianyi.platforms.Ascend_910B.stable_diffusion import main as generate


def main(name, loader):
    def load_pipeline(config, *, device):
        pipe = loader(config, device=device)
        use_exact_geglu(pipe.unet)
        if pipe.text_encoder.config.hidden_act == "gelu":
            for layer in pipe.text_encoder.modules():
                if isinstance(layer, XLMRobertaIntermediate):
                    layer.intermediate_act_fn.forward = gelu
        return pipe

    generate(name, load_pipeline)
