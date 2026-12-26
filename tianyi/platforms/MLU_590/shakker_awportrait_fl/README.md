# AWPortrait-FL on MLU590

[AWPortrait-FL](https://huggingface.co/Shakker-Labs/AWPortrait-FL) is a FLUX.1-dev fine-tune for portraits and fashion photography. The launcher downloads the full Diffusers checkpoint from Hugging Face.

## Inference

Use the shared MLU590 image. The pipeline runs in BF16 and uses the checkpoint scheduler, 24 steps and guidance 3.5 at 768 × 1024.

```sh
bash tianyi/platforms/MLU_590/shakker_awportrait_fl/run.sh \
    --prompt 'a portrait of a violinist in soft window light' --seed 42 --output /outputs/portrait.png
```

## Evaluation

GenEval uses the first 100 prompts with CPU seeds 42–141. The reported score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_fl
```
