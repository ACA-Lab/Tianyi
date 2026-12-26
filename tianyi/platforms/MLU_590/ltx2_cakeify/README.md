# LTX-2 Cakeify on MLU590

[Cakeify v2](https://huggingface.co/kabachuha/ltx2-cakeify) animates a photograph so the subject looks like a cake being cut. The launcher downloads the LTX-2 19B FP8 checkpoint, text encoder and both LoRAs from the [Hugging Face revisions used on A100](../../../models/ltx2_cakeify/config.json).

## Inference

The [workflow](../../../models/ltx2_cakeify/workflow.json) adds `c4k3 cakeify it` to the prompt. It samples 121 frames at 576 × 320 with eight Euler ancestral CFG++ steps and CFG 4, then writes a 24 fps MP4.

Example input · [bear.jpg](../../../models/ltx2_cakeify/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx2_cakeify/run.sh \
  --image /workspace/tianyi/models/ltx2_cakeify/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_cakeify
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads 15 image and prompt pairs and uses seeds 42–56. The mean across ten dimensions was **0.7816** on MLU590 and **0.7626** on A100.
