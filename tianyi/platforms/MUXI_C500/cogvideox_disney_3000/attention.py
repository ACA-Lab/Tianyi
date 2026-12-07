"""Split CogVideoX attention queries into blocks for C500 memory limits."""

from types import FunctionType

from torch.nn import functional as F

QUERY_ROWS = 1024


class QueryAttention:
    def __getattr__(self, name):
        return getattr(F, name)

    def scaled_dot_product_attention(
        self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
    ):
        if query.size(-2) <= QUERY_ROWS or dropout_p or is_causal:
            return F.scaled_dot_product_attention(
                query, key, value, attn_mask, dropout_p, is_causal
            )

        # The full keys and values remain visible to each query block.
        row_mask = (
            attn_mask is not None and attn_mask.ndim >= 2 and attn_mask.size(-2) != 1
        )
        output = None
        for start in range(0, query.size(-2), QUERY_ROWS):
            end = start + QUERY_ROWS
            mask = attn_mask[..., start:end, :] if row_mask else attn_mask
            block = F.scaled_dot_product_attention(
                query[..., start:end, :], key, value, mask
            )
            if output is None:
                output = block.new_empty(
                    (*block.shape[:-2], query.size(-2), block.size(-1))
                )
            output[..., start:end, :] = block
        return output


class ChunkedCogVideoXAttention:
    def __init__(self, processor, attention):
        self.processor = processor
        method = type(processor).__call__
        self.call = FunctionType(
            method.__code__,
            {**method.__globals__, "F": attention},
            argdefs=method.__defaults__,
        )
        self.call.__kwdefaults__ = method.__kwdefaults__

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        return self.call(
            self.processor,
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask=attention_mask,
            image_rotary_emb=image_rotary_emb,
        )


def chunk_queries(transformer):
    attention = QueryAttention()
    transformer.set_attn_processor(
        {
            name: ChunkedCogVideoXAttention(processor, attention)
            for name, processor in transformer.attn_processors.items()
        }
    )
