# Model Hub SVD XT on Ascend 910B

[Model Hub SVD XT](https://huggingface.co/model-hub/stable-video-diffusion-img2vid-xt/tree/1d895bc95aff6e2cf61019a61e1f9ad7964f1889) animates a single image into 25 frames at 1024 × 576 and 7 fps.

```sh
tianyi/platforms/Ascend_910B/model_hub_svd_xt/run.sh \
  --image /workspace/tianyi/models/model_hub_svd_xt/bear.jpg --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model model_hub_svd_xt
```

The mean across ten [VBench I2V](../../../../evaluation/vbench_i2v/) dimensions was **0.824530** on 15 images (A100 **0.823852**).
