# Magic Wan Image V2

Generate a single 768 × 768 image from a one-frame latent using the FP8 Wan checkpoint, FP16 UMT5 encoder on CPU and Wan 2.1 VAE. The A100 run used 30 Euler steps, the beta schedule, CFG 3 and model shift 4. [Checkpoint](https://huggingface.co/wikeeyang/Magic-Wan-Image-V2/tree/6a9ebe6b929d78d5cb2f8bc6253be31a061963c3) · [Text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d) · [Workflow](workflow.json)

```sh
bash tianyi/models/magic_wan_image_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/magic_wan_image_v2/bench.png
```

GenEval accepted 78/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.8875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model magic_wan_image_v2
```
