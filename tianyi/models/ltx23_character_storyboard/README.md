# LTX 2.3 Multi-Reference Character Storyboard

Each VBench prompt supplies one reference image. The workflow center-crops it to 768 × 512 and generates 97 frames with the target LoRA at strength 1. The archived run used eight steps and a tiled GPU VAE decode. Multi-reference consistency was outside the scope of this score. [Model release](https://huggingface.co/Muapi/ltx_2.3_multi-ref-character-storyboard/tree/2cf73bbfc28f26f81d656f7a0f1956a1ec9aae0d) · [ComfyUI workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_character_storyboard/run.sh --image /workspace/tianyi/models/ltx23_character_storyboard/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_character_storyboard/sample.mp4
```

The full 15-video subset scored **0.7871295060906514** across 10 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_character_storyboard
```
