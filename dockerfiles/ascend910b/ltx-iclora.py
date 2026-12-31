"""Load the IC-LoRA nodes without the optional EXR codecs."""

from .decoder_noise import DecoderNoise
from .easy_samplers import LTXVInContextSampler
from .stg import STGGuiderAdvancedNode

NODE_CLASS_MAPPINGS = {
    "LTXVInContextSampler": LTXVInContextSampler,
    "Set VAE Decoder Noise": DecoderNoise,
    "STGGuiderAdvanced": STGGuiderAdvancedNode,
}
