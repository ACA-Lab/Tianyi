# Z-Image Alexandra Chando LoRA

Load the named LoRA at scale 1 on the BF16 Z-Image-Turbo base using model CPU offload. The model collection supplies several adapters. The archived run selected its Alexandra Chando checkpoint. The benchmark used 512 × 512 images, 9 steps, guidance 0 and a CPU generator. [Model](https://huggingface.co/nphSi/Z-Image-Lora/tree/f452fa0701d02571d7fb1edbcd7654a4e0244676) · [Configuration](config.json)

```sh
bash tianyi/models/z_image_alexandra_chando/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_alexandra_chando/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_alexandra_chando
```
