# EvoSDXL-JP v1 on MLU590

[Sakana AI's EvoSDXL-JP](https://huggingface.co/SakanaAI/EvoSDXL-JP-v1)
combines SDXL checkpoints in two stages and uses a Japanese text encoder.
The CPU merges the U-Nets and fuses the Lightning LoRA. Text encoding,
denoising and VAE decoding run on one MLU590 in FP16.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the Japanese components from ModelScope and the
other weights from Hugging Face. Allow enough host memory for the merge.

```sh
bash tianyi/platforms/MLU_590/evo_sdxl_jp/run.sh \
  --prompt '桜の下で眠る犬' --seed 42 --output /outputs/evo_sdxl_jp.png
```

## Evaluation

The author's example uses 4 steps and guidance 0. The [A100 and MLU590 settings](../../../models/evo_sdxl_jp/config.json)
for GenEval use 50 Euler steps with trailing timesteps, guidance 7.5 and
512 × 512 images. The first 100 prompts use CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model evo_sdxl_jp
```
