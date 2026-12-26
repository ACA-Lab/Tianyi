"""Keep Qwen rotary frequencies exact and rotate real pairs on MLU."""

import inspect

import torch


def install(module):
    original_rotate = module.apply_rotary_emb_qwen
    original_frequencies = module.QwenEmbedRope.forward

    uses_max_length = (
        "max_txt_seq_len" in inspect.signature(original_frequencies).parameters
    )

    def rotate(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
        if use_real or torch.is_complex(freqs_cis):
            return original_rotate(x, freqs_cis, use_real, use_real_unbind_dim)
        real, imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
        cosine, sine = freqs_cis.unsqueeze(1).unbind(-1)
        return (
            torch.stack(
                (real * cosine - imag * sine, real * sine + imag * cosine), dim=-1
            )
            .flatten(3)
            .to(x.dtype)
        )

    def frequencies(
        self, video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None
    ):
        cpu = torch.device("cpu")
        if uses_max_length:
            if max_txt_seq_len is None:
                max_txt_seq_len = (
                    max(txt_seq_lens)
                    if isinstance(txt_seq_lens, list)
                    else txt_seq_lens
                )
            pairs = original_frequencies(
                self, video_fhw, device=cpu, max_txt_seq_len=max_txt_seq_len
            )
        else:
            pairs = original_frequencies(self, video_fhw, txt_seq_lens, device=cpu)
        return tuple(
            torch.view_as_real(pair).contiguous().to(device or "cpu") for pair in pairs
        )

    module.QwenEmbedRope.forward = frequencies
    module.apply_rotary_emb_qwen = rotate


def cache_frequencies(rope):
    forward = rope.forward
    cache = {}

    def frequencies(video_fhw, device=None, max_txt_seq_len=None):
        key = (repr(video_fhw), device, max_txt_seq_len)
        if key not in cache:
            if len(cache) == 8:
                cache.pop(next(iter(cache)))
            cache[key] = forward(
                video_fhw, device=device, max_txt_seq_len=max_txt_seq_len
            )
        return cache[key]

    rope.forward = frequencies
