# FLUX.1 Dev Dedistilled Mix Tuned FP8

Generate images on one A100 with the Dev FP8 checkpoint. The ComfyUI graph uses FLUX guidance 3.5 and eight Euler steps on the simple schedule at 768 × 768. ComfyUI stored the transformer weights in FP8 E4M3FN and cast them to BF16 for computation. [Checkpoint](https://huggingface.co/wikeeyang/Flux.1-Dedistilled-Mix-Tuned-fp8/tree/aa921713d364c8e460fbb356601d5e011fea7979) · [Workflow](workflow.json)

```sh
bash tianyi/models/flux_dev_dedistilled_mix_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev_dedistilled_mix_fp8/bench.png
```

GenEval accepted 78/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.8875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_dev_dedistilled_mix_fp8
```
