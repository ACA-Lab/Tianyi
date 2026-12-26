# LTX-2 Eat on MetaX C500

LTX-2 Eat animates a conditioning image with a fine-tuned adapter for eating
motions. The workflow uses the LTX-2 19B FP8 checkpoint with BF16 sampling
and a distilled LoRA that updates both the denoiser and text projection.
It generates 65 frames with audio at 512 × 512 and 24 fps using eight
Euler ancestral CFG++ steps and CFG 4.

Select a render node and use the shared C500 image.

Example input · [bear.jpg](../../../models/ltx2_eat/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx2_eat/run.sh \
  --image /workspace/tianyi/models/ltx2_eat/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_eat/sample.mp4
```

The launcher downloads the published weights on first use. [Eat adapter](https://huggingface.co/kabachuha/ltx2-eat/tree/999b0a645d2c6802272caeeb5118b5a3bab332f3) · [LTX-2](https://huggingface.co/Lightricks/LTX-2) · [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_eat
```

C500 scored **0.738756** on the 15 frozen image–prompt pairs. The same CPU judges
scored the archived A100 clips **0.732522**. [Evaluation](../../../../evaluation/vbench_i2v/README.md)
