"""Project ArcFace features into the CLIP prompt used by Arc2Face."""

from types import MethodType

import torch
import torch.nn.functional as F
from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask


def clip_attention(
    self,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    # CLIP 4.36 scaled the queries before bmm and kept the softmax in FP16.
    batch, length, width = hidden_states.shape

    def heads(tensor):
        return (
            tensor.view(batch, length, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .reshape(-1, length, self.head_dim)
        )

    query = heads(self.q_proj(hidden_states) * self.scale)
    key = heads(self.k_proj(hidden_states))
    value = heads(self.v_proj(hidden_states))
    scores = torch.bmm(query, key.transpose(1, 2)).view(
        batch, self.num_heads, length, length
    )
    for mask in (causal_attention_mask, attention_mask):
        if mask is not None:
            scores = scores + mask
    weights = scores.reshape(-1, length, length).softmax(dim=-1)
    result = torch.bmm(weights, value).view(
        batch, self.num_heads, length, self.head_dim
    )
    result = result.transpose(1, 2).reshape(batch, length, width)
    return self.out_proj(result), weights.view_as(scores) if output_attentions else None


def bind_clip_attention(encoder):
    for layer in encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(clip_attention, attention)


def project_face(pipe, embedding):
    tokenizer = pipe.tokenizer
    text = pipe.text_encoder.text_model
    ids = tokenizer(
        "photo of a id person",
        truncation=True,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids.to(pipe.device)
    tokens = text.embeddings.token_embedding(ids)
    identity = tokenizer.encode("id", add_special_tokens=False)[0]
    tokens[ids == identity] = F.pad(
        embedding, (0, tokens.shape[-1] - embedding.shape[-1])
    )
    hidden = text.embeddings(input_ids=ids, inputs_embeds=tokens)
    mask = _create_4d_causal_attention_mask(
        ids.shape, hidden.dtype, device=hidden.device
    )
    encoded = text.encoder(inputs_embeds=hidden, causal_attention_mask=mask)
    return text.final_layer_norm(encoded[0])
