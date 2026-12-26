# MOVA-360p on MLU590

[MOVA](https://github.com/OpenMOSS/MOVA) animates a reference image and generates a synchronized audio track. The video and audio models run on one MLU590. Diffusers moves weights from host memory layer by layer. The MLU keeps a copy of the active video model’s linear weights until the sampler switches models or begins decoding.

## Inference

From the repository root, run the following command with the shared MLU590 image.

Example input · [input.jpg](../../../models/mova_360p/input.jpg)

```bash
bash tianyi/platforms/MLU_590/mova_360p/run.sh \
  --image /workspace/tianyi/models/mova_360p/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/waves.mp4
```

The first run downloads [MOVA-360p](https://huggingface.co/OpenMOSS-Team/MOVA-360p) from Hugging Face. The sampler uses 50 steps, guidance 5 and shift 5. The output has 193 frames at 640 × 352, 24 fps and 48 kHz audio.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model mova_360p
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 reference images and prompts with seeds 42–56. The ten dimensions measure the video only. The generated clips and scores are saved under `outputs/mova_360p/vbench-i2v15-mlu590`.
