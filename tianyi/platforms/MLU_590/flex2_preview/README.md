# Flex.2 Preview on MLU590

Flex.2 Preview generates 1024 × 1024 images from text. The archived workflow uses the author's FlexTools node with Euler sampling, the Simple scheduler and 50 steps. The MLU path runs BF16 denoising on the accelerator and uses ComfyUI's CPU fallback for FP64 rotary tables. [Checkpoint](https://huggingface.co/ostris/Flex.2-preview/tree/04512ad16ef6072afba83ec30fa2f1ea95cd5636)

## Inference

```sh
bash tianyi/platforms/MLU_590/flex2_preview/run.sh --prompt "A greenhouse at sunrise" --seed 42 --output /outputs/flex2_preview/sample.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flex2_preview
```

The archived GenEval score was 0.675 on both A100 and MLU590.
