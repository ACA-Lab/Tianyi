# DucHaiten AIart on MetaX C500

[DucHaiten AIart](https://huggingface.co/DucHaiten/DucHaitenAIart/tree/6610784a2ca1a19fc06479ce13853e4a7a3f2687)
is a Stable Diffusion model for stylized illustrations.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/duchaiten_aiart/run.sh \
  --prompt 'a lighthouse on a rocky island' --seed 42 \
  --output /outputs/duchaiten_aiart/sample.png
```

The runner loads FP16 weights and switches to FP32 for generation. It uses 20 DPM++ 2S Ancestral Karras steps, guidance 7.5 and 512 × 512 output. A CPU generator supplies the initial and ancestral noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model duchaiten_aiart
```
