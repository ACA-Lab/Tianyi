# VOID lime evaluation

The 2026 VOID author release pairs a lime-and-glass clip with a quadmask and the prompt “A lime falls on the table.” The score measures preservation of the background on the 46 source frames, excluding 39 frames added by the author's temporal padding. [Author sample](https://github.com/netflix/void-model/tree/e3914f8f551dd4b880661991fd6b28cd1699a97a/sample/lime)

```bash
python3 evaluation/void_lime/evaluate.py prepare --work-dir outputs/void
GPU_ID=0 tianyi/models/void_video_edit/run.sh --input-dir /outputs/void/lime \
  --output-dir /outputs/void/result --seed 42 --save-tensor
scripts/run_a100.sh a100-cu124-void-score python evaluation/void_lime/evaluate.py score \
  --work-dir /outputs/void --tensor /outputs/void/result/frames.pt
```

The scorer compares the pre-encode RGB tensor against the author-preprocessed source at 672 × 384. PSNR uses pixels labeled background-keep by the quadmask. The archived score was **36.48 dB**. The sample provides no counterfactual video of the scene with the glass removed.

## MetaX C500

~~~sh
python3 -m evaluation.void_lime.evaluate_MUXIC500
~~~

The C500 run used the same sample, mask, prompt and seed and scored **35.76130 dB**. Use `--score-only` to evaluate the saved tensor at `result/frames.pt` under `--output-dir`. [C500 inference](../../tianyi/platforms/MUXI_C500/void_video_edit/README.md)
