# Juggernaut X v10 on MLU590

[Juggernaut X](https://huggingface.co/RunDiffusion/Juggernaut-X-v10/tree/35e4f3ccbe745c3e1221715d04a452aaa1ee5761) is RunDiffusion’s SDXL model for photorealistic images.
The first run downloads the original single-file checkpoint with its built-in VAE
and the SDXL base configuration from Hugging Face.

## Inference

The [Karras preset](../../../models/juggernaut_x_v10_karras/config.json) uses DPM++ 2M, 35 steps and guidance 5 at 832 × 1216.
The prompt goes to both text encoders. As in the author’s example, the pipeline
receives no negative prompt. Run from the repository root.

```sh
bash tianyi/platforms/MLU_590/juggernaut_x_v10_karras/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
Both platforms draw the initial noise with a CPU generator.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_x_v10_karras
```
