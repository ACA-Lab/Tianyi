# OpenNiji-V2 on MLU590

[OpenNiji-V2](https://huggingface.co/ShoukanLabs/OpenNiji-V2/tree/0f080a619bd929385229d7009fe7c4a4a173bdf0)
is a Stable Diffusion model for text-to-image illustration. The first run
downloads the checkpoint and the SD 1.5 configuration from Hugging Face.
Both platforms use the same [weights and sampling settings](../../../models/open_niji_v2/config.json).

## Inference

The text encoder, U-Net and VAE come from the OpenNiji-V2 checkpoint.
They run on one MLU590 in FP16. The CPU draws the initial noise for a
512 × 512 image. Sampling uses 50 PNDM steps, guidance 7.5 and an empty
negative prompt.

```bash
bash tianyi/platforms/MLU_590/open_niji_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images
with seeds 42–141. The MLU detector scores 80 single-object and 20
two-object prompts. The final score averages the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model open_niji_v2
```

Results are saved in `outputs/open_niji_v2/geneval100-mlu590/geneval_metrics.json`.
