# Model Hub Stable Video Diffusion XT on MLU590

This FP16 model animates a reference image on one MLU590. It uses the same 25 Euler steps, motion bucket 127, noise augmentation 0.02 and two-frame decode chunks as the A100 entry. The output is 25 frames at 1024 × 576 and 7 fps. The original RGB image goes directly to the pipeline. [Model release](https://huggingface.co/model-hub/stable-video-diffusion-img2vid-xt/tree/1d895bc95aff6e2cf61019a61e1f9ad7964f1889)

Example input · [bear.jpg](../../../models/model_hub_svd_xt/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/model_hub_svd_xt/run.sh \
  --image /workspace/tianyi/models/model_hub_svd_xt/bear.jpg --seed 42 \
  --output /outputs/model_hub_svd_xt/bear.mp4
```

The evaluation command downloads the 15 VBench I2V conditions and scores the generated clips with the shared VBench runtime. The archived MLU590 score was **0.843326**. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model model_hub_svd_xt
```
