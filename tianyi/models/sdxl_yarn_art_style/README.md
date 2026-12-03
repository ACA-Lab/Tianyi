# SDXL Yarn Art Style

The A100 run applied SDXL Yarn Art Style to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/Norod78/SDXL-YarnArtStyle-LoRA/tree/8432348c36eb709d29f2a79520c64245ef371085)

```sh
bash tianyi/models/sdxl_yarn_art_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_yarn_art_style/bench.png
python3 evaluation/geneval/evaluate.py --model sdxl_yarn_art_style
```

GenEval accepted 80/80 single-object images and 11/20 two-object images. The category mean was **0.775**. [Evaluation](../../../evaluation/geneval)
