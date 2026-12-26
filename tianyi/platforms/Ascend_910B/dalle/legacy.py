"""Restore the separate encoder and decoder embeddings in the Flax Community BART."""

import torch
from transformers import BartConfig, BartForConditionalGeneration, BartTokenizer
from transformers.models.bart.modeling_bart import BartDecoder

from .arrays import flatten, restore
from .flax_ops import prepare


def load_weights(model, path):
    state = {}
    for name, array in flatten(restore(path.read_bytes())).items():
        tensor = torch.from_numpy(array.copy())
        if name == "model.decoder_embed.embedding":
            name = "model.decoder.embed_tokens.weight"
        elif name.endswith(".kernel"):
            name = name.removesuffix(".kernel") + ".weight"
            tensor = tensor.T.contiguous()
        elif name.endswith(".scale"):
            name = name.removesuffix(".scale") + ".weight"
        elif name.endswith(".embedding"):
            name = name.removesuffix(".embedding") + ".weight"
        state[name] = tensor
    state["model.encoder.embed_tokens.weight"] = state["model.shared.weight"]
    model.load_state_dict(state)


class Bart:
    def __init__(self, root, model):
        cfg = BartConfig.from_pretrained(str(root), local_files_only=True)
        cfg._attn_implementation = "eager"
        cfg.tie_word_embeddings = False
        bart = BartForConditionalGeneration(cfg)
        dc = BartConfig.from_dict(cfg.to_dict())
        dc.max_position_embeddings = cfg.max_position_embeddings_decoder
        dc.vocab_size = cfg.vocab_size_output
        dc._attn_implementation = "eager"
        bart.model.decoder = BartDecoder(dc)
        bart.lm_head = torch.nn.Linear(cfg.d_model, cfg.vocab_size_output, bias=False)
        bart.register_buffer("final_logits_bias", torch.zeros(1, cfg.vocab_size_output))
        load_weights(bart, root / "flax_model.msgpack")
        self.bart = prepare(bart)
        self.tok = BartTokenizer.from_pretrained(str(root), local_files_only=True)

    def encode(self, prompts):
        inputs = self.tok(
            prompts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128,
        ).to("npu:0")
        enc = self.bart.model.encoder(**inputs, return_dict=True)
        past = None

        def decode(token, step):
            nonlocal past
            out = self.bart.model.decoder(
                input_ids=token,
                encoder_hidden_states=enc.last_hidden_state,
                encoder_attention_mask=inputs["attention_mask"],
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            return (
                self.bart.lm_head(out.last_hidden_state[:, -1])
                + self.bart.final_logits_bias
            )

        return decode
