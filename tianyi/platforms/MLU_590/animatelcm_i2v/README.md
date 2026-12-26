# AnimateLCM-I2V on MLU590

AnimateLCM-I2V animates a reference image using SD 1.5, a motion checkpoint and a spatial LoRA. The adapter uses the A100 settings with four LCM steps, guidance 1, motion scale and LoRA alpha 0.8, and 16 frames at 512 × 512 and 8 fps. Weights download from the pinned Hugging Face revisions on first use. [A100 model and weights](../../../models/animatelcm_i2v/README.md)

Example input · [bear.jpg](../../../models/animatelcm_i2v/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/animatelcm_i2v/run.sh \
  --image /workspace/tianyi/models/animatelcm_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/animatelcm.mp4
```

The evaluation command downloads the 15 VBench I2V conditions, generates the videos on MLU590, and scores ten dimensions with the shared VBench CPU runtime. The archived MLU590 score was **0.724586**. [VBench I2V](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model animatelcm_i2v
```
