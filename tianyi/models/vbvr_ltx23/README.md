# VBVR-LTX 2.3

The single-A100 run uses the DiffSynth LTX 2.3 pipeline with the VBVR LoRA and Gemma 3 text encoder. It conditions frame zero on the reference image and generates 33 frames at 576 × 320 in 40 steps. The author exporter writes the MP4 at 16 fps with the generated audio. [Author code](https://github.com/Video-Reason/VBVR-Wan2.2/tree/14883ca418249c2d36e48c9f7935b93a87df047a) · [Adapter](https://huggingface.co/Video-Reason/VBVR-LTX2.3-diffsynth/tree/05d6c61f4b53612c308bfa784e6e83ba6438d01a) · [Sampling settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/vbvr_ltx23/run.sh --image /workspace/tianyi/models/vbvr_ltx23/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/vbvr-ltx23.mp4
python3 evaluation/vbench_i2v/evaluate.py --model vbvr_ltx23
```

Run `M002166-i2v-04` scored **0.827683** across 10 VBench I2V dimensions on 15 reference-image and prompt pairs. [Evaluation](../../../evaluation/vbench_i2v/README.md)
