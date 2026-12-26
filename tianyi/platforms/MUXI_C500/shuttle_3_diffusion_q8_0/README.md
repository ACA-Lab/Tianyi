# Shuttle 3 Diffusion Q8_0 on MetaX C500

Shuttle 3 generates images from text in four steps. The [A100 loader](../../../models/shuttle_3_diffusion_q8_0/infer.py)
combines the [Q8_0 GGUF transformer](https://huggingface.co/shuttleai/shuttle-3-diffusion-GGUF)
with the [Shuttle 3 text encoders and VAE](https://huggingface.co/shuttleai/shuttle-3-diffusion).
Both platforms use BF16 computation and model CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the weights from Hugging Face. The pipeline uses 1024 × 1024 pixels,
guidance 3.5 and a maximum sequence length of 256.

```sh
bash tianyi/platforms/MUXI_C500/shuttle_3_diffusion_q8_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with CPU seeds 42–141. The CPU detector scored 80 of 80 single-object
and 15 of 20 two-object images as correct on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_3_diffusion_q8_0
```
