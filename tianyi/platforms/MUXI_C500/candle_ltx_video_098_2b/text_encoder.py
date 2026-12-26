"""Load the Candle Q5_K_M text encoder into a CPU T5 model."""

import torch
from gguf import GGUFReader, dequantize
from tokenizers import Tokenizer
from transformers import T5Config, T5EncoderModel

LAYERS = {
    "attn_q": "0.SelfAttention.q",
    "attn_k": "0.SelfAttention.k",
    "attn_v": "0.SelfAttention.v",
    "attn_o": "0.SelfAttention.o",
    "attn_norm": "0.layer_norm",
    "attn_rel_b": "0.SelfAttention.relative_attention_bias",
    "ffn_norm": "1.layer_norm",
    "ffn_gate": "1.DenseReluDense.wi_0",
    "ffn_up": "1.DenseReluDense.wi_1",
    "ffn_down": "1.DenseReluDense.wo",
}


def parameter_name(name):
    if name == "token_embd.weight":
        return "shared.weight"
    if name == "enc.output_norm.weight":
        return "encoder.final_layer_norm.weight"
    _, _, block, layer, _ = name.split(".")
    return f"encoder.block.{block}.{LAYERS[layer]}.weight"


def load_encoder(path):
    config = T5Config(
        vocab_size=32128,
        d_model=4096,
        d_kv=64,
        d_ff=10240,
        num_layers=24,
        num_heads=64,
        feed_forward_proj="gated-gelu",
        relative_attention_num_buckets=32,
        layer_norm_epsilon=1e-6,
        is_encoder_decoder=False,
    )
    with torch.device("meta"):
        encoder = T5EncoderModel(config)
    state = {}
    for tensor in GGUFReader(str(path)).tensors:
        data = dequantize(tensor.data, tensor.tensor_type)
        state[parameter_name(tensor.name)] = torch.from_numpy(
            data.reshape(tuple(reversed(tensor.shape))).copy()
        )
    state["encoder.embed_tokens.weight"] = state["shared.weight"]
    encoder.load_state_dict(state, assign=True)
    return encoder.eval()


def encode_prompts(directory, requests):
    encoder = load_encoder(directory / "t5-v1_1-xxl-encoder-Q5_K_M.gguf")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    embeddings = []
    for row in requests:
        tokens = tokenizer.encode(row["prompt"], add_special_tokens=True)
        ids = torch.tensor([(tokens.ids + [0] * 128)[:128]])
        mask = torch.tensor([(tokens.attention_mask + [0] * 128)[:128]])
        hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        embeddings.append((hidden, mask))
    return embeddings
