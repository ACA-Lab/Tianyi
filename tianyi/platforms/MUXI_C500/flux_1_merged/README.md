# FLUX.1 Merged on MetaX C500

FLUX.1 Merged is a text-to-image checkpoint that generates 1184 × 880
images in four steps. Both platforms use BF16, model CPU offloading,
guidance 3.5, a 512-token limit and a device-local seed.
[Published FLUX.1 Merged checkpoint](https://huggingface.co/sayakpaul/FLUX.1-merged/tree/a561fd697deb88e5538ebd19e176d726012333cf)

Run from the repository root with the shared C500 image. The launcher
downloads the pinned checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_1_merged/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/flux-merged.png
```

The evaluator uses the frozen 100 GenEval prompts and seeds 42–141.
Mean category accuracy was 0.95 on A100 and 0.91875 on C500.
[GenEval dataset and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_merged
```
