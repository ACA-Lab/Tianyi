# USO on MetaX C500

[USO](https://github.com/bytedance/USO) uses a reference image to guide
FLUX.1-dev. This runner pairs the author's [portrait](https://github.com/bytedance/USO/blob/6587514aa3adf8e8f46e5f7e804239651d30b32d/assets/gradio_examples/identity1.jpg)
with each prompt. It uses the [A100 settings](../../../models/uso/config.json)
with the rank-128 subject adapter, CPU offload, 25 steps, guidance 4 and
512 × 512 output.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Place the shared
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) at
`outputs/a100-trig.npz` to reproduce both noise draws. The first run downloads
the [adapter and projector](https://huggingface.co/bytedance-research/USO),
[SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384),
[T5](https://huggingface.co/google/t5-v1_1-xxl), [CLIP](https://huggingface.co/openai/clip-vit-large-patch14)
and [FLUX.1-dev](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev).

```sh
bash tianyi/platforms/MUXI_C500/uso/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#uso-on-c500) uses the
same portrait for the first 100 prompts. Run the batch in order because
each reference encoding advances the VAE generator.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model uso
```
