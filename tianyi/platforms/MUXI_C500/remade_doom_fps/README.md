# Remade Doom FPS on MetaX C500

The [Doom FPS LoRA](https://huggingface.co/Remade-AI/Doom-FPS) gives [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) a first-person video game style. The runner merges 400 adapter pairs in FP32 on CPU, then places the BF16 transformer on one C500. T5 stays on CPU.

## Inference

Build the shared image from the repository root and select your card. The first run downloads the base model and adapter from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/remade_doom_fps/run.sh \
  --prompt 'A first-person view down a corridor lit by red lamps.' \
  --seed 42 --output /outputs/corridor.mp4
```

The [A100 settings](../../../models/remade_doom_fps/config.json) produce 33 frames at 480 × 320 and 8 fps using 12 UniPC steps, guidance 6 and shift 5.

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_doom_fps
```

The [VBench short-clip evaluation](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and reports the mean of 16 dimension scores.
