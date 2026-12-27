"""Sample 512-pixel images with ruDALL-E Malevich on Ascend 910B."""

from functools import partial
from pathlib import Path

import numpy as np
import torch

from tianyi.models.rudalle_malevich import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words


def draw(logits, seed, step, sampling):
    filtered = infer.filter_logits(logits.float().cpu(), stable=True, **sampling)
    probabilities = filtered.softmax(-1)[0]
    columns = torch.where(probabilities > 0)[0]
    # Each token consumes one Philox block per vocabulary entry on A100.
    raw = philox_words(seed, columns.numpy(), step)[0]
    uniform = (raw.astype(np.float32) + 0.5) * np.float32(2**-32)
    eps = np.finfo(np.float32).eps / 2
    noise = np.where(uniform >= 1 - eps, eps, -np.log(uniform))
    index = (probabilities[columns] / torch.from_numpy(noise)).argmax()
    return int(columns[index])


def next_token(model, token, position, cache, masks):
    hidden = model.image_embeddings(token) + position
    hidden = (hidden.float() * 0.1).half() + (hidden.detach().float() * 0.9).half()
    for index, layer in enumerate(model.transformer.layers):
        attention = layer.attention
        x = layer.input_layernorm(hidden)
        query, key, value = [
            attention._transpose_for_scores(t)
            for t in attention.query_key_value(x).chunk(3, -1)
        ]
        # Only the newest query needs attention over the entire prefix.
        old_key, old_value = cache[index][:2]
        key = torch.cat((old_key, key), -2)
        value = torch.cat((old_value, value), -2)
        cache[index] = (key, value)
        scores = attention._calculate_attention_scores(query, key, masks[index])
        context = scores.float().softmax(-1).half() @ value
        output = attention.dense(context.transpose(1, 2).reshape(1, 1, -1)).clamp(
            -65504, 65504
        )
        hidden = hidden + layer.before_first_addition_layernorm(output)
        hidden = hidden + layer.before_second_addition_layernorm(
            layer.mlp(layer.post_attention_layernorm(hidden))
        )
    return model.to_logits(model.transformer.final_layernorm(hidden))[
        :, -1, model.vocab_size :
    ]


@torch.inference_mode()
def generate(pipeline, prompt, *, seed, **sampling):
    from rudalle import utils

    tokenizer, wrapper, vae = pipeline
    model = wrapper.module
    utils.seed_everything(seed)
    ids = tokenizer.encode_text(prompt.lower().strip(), 128).unsqueeze(0).to("npu:0")
    mask = torch.ones(1, 1, 1152, 1152, dtype=torch.float16, device=ids.device).tril()
    logits, cache = model(ids, mask, use_cache=True)
    codes = [draw(logits[:, -1, model.vocab_size :], seed, 0, sampling)]
    positions = model.get_image_pos_embeddings(torch.empty(1, 1024))
    layer_masks = [model.transformer._get_layer_mask(i).half() for i in range(24)]
    for step in range(1, 1024):
        token = torch.tensor([[codes[-1]]], dtype=torch.long, device=ids.device)
        row = step + ids.size(1) - 1
        masks = [mask[None, None, row : row + 1, : row + 1] for mask in layer_masks]
        logits = next_token(model, token, positions[:, step - 1 : step], cache, masks)
        codes.append(draw(logits, seed, step, sampling))
    image = vae.decode(torch.tensor([codes], device=ids.device, dtype=torch.long))
    return utils.torch_tensors_to_pil_list(image)[0]


if __name__ == "__main__":
    torch.set_num_threads(1)
    use_fp32()
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
