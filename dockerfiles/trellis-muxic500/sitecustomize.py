"""Select the MetaX sparse backend for the TRELLIS runtime."""

import os

os.environ["SPARSE_BACKEND"] = "metax"
os.environ["ATTN_BACKEND"] = "flash_attn"
os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TRELLIS_DINO_SOURCE"] = "/opt/tianyi/trellis-muxic500/dinov2"
os.environ["MACA_MPS_MODE"] = "1"
os.environ["PYTORCH_CONFIG_STREAM_POOLS"] = "1,1,1"
