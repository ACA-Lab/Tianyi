"""Register the upstream LTX nodes used by the static depth workflow."""

from .decoder_noise import DecoderNoise
from .easy_samplers import LTXVInContextSampler
from .stg import STGGuiderAdvancedNode

NODE_CLASS_MAPPINGS = {
    "Set VAE Decoder Noise": DecoderNoise,
    "LTXVInContextSampler": LTXVInContextSampler,
    "STGGuiderAdvanced": STGGuiderAdvancedNode,
}
