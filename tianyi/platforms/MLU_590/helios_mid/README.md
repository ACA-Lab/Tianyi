# Helios-Mid on MLU590

Helios-Mid uses the checkpoint’s HeliosScheduler to generate 33 frames at 448 × 256 and 16 FPS. The paired A100 and MLU runs used two steps per pyramid stage and guidance 4. The BF16 model stays on one MLU590 while the scheduler keeps its original FP64 state on CPU. [Checkpoint](https://huggingface.co/BestWishYsh/Helios-Mid/tree/477c55427ec0ea774bdebd0fbe736313cfc5a312) · [Sampling settings](../../../models/helios_mid/config.json)

```sh
bash tianyi/platforms/MLU_590/helios_mid/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/helios_mid/sample.mp4
```

The paired 15-prompt VBench runs scored **0.296755** on MLU590 and **0.291535** on A100. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model helios_mid
```
