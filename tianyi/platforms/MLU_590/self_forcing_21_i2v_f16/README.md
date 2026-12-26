# Self-Forcing 2.1 I2V 1.3B F16 GGUF on MLU590

This checkpoint animates a reference image using the Wan VACE workflow. It uses the F16 GGUF denoiser, UMT5 XXL in FP16 and the Wan 2.1 VAE. The graph generates 49 frames at 480 × 832 and 16 fps with 30 UniPC steps, the simple scheduler, shift 5 and CFG 5. [Denoiser](https://huggingface.co/Nichonauta/Self-Forcing2.1-I2V-1.3B-GGUF/tree/ece66d0279c54c6fb7192807586198d15b2c944d) · [Text encoder and VAE](https://modelscope.cn/models/Comfy-Org/Wan_2.1_ComfyUI_repackaged)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the model files. The command writes the clip to `outputs/self-forcing.mp4`.

Example input · [bear.jpg](../../../models/self_forcing_21_i2v_f16/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/self_forcing_21_i2v_f16/run.sh \
  --image /workspace/tianyi/models/self_forcing_21_i2v_f16/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/self-forcing.mp4
```

## Evaluation

The evaluator generates 15 clips on MLU590 and runs the 10 VBench I2V judges on CPU in the shared image. The archived run scored **0.712886**. [Reference images and judges](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model self_forcing_21_i2v_f16
```

The run saves videos and `vbench_metrics.json` under `outputs/self_forcing_21_i2v_f16/vbench-i2v15-mlu590/`.
