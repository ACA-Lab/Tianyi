# LTX-2 Camera Control Jib Down on MLU590

The Jib Down LoRA lowers the camera to reveal more of the scene. The runner downloads the
FP8 LTX-2 checkpoint, Gemma encoder and two LoRAs from Hugging Face. It uses
camera LoRA scale 1.0, distilled LoRA scale 0.5, eight Euler ancestral CFG++
steps and guidance 4 to produce 65 frames at 576 × 320 and 24 fps.
[Author checkpoint](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Down)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```bash
tianyi/platforms/MLU_590/ltx2_camera_jib_down/run.sh \
  --prompt "The camera descends from a balcony toward the desks and chairs below." --seed 42 --output /outputs/clip.mp4
```

VBench uses 15 fixed text prompts and averages the 16 dimension scores.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx2_camera_jib_down
```
