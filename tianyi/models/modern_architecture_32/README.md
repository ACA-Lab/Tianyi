# Modern Architecture 32

Generate 32 × 32 RGB images with the FP32 U-Net and DDPM scheduler from the published checkpoint. The A100 run used 20 steps and one CUDA noise generator per image. [Checkpoint](https://huggingface.co/benlehrburger/modern-architecture-32/tree/850a208a07c817d2ca29075caec648abf7914ea1)

```sh
bash tianyi/models/modern_architecture_32/run.sh --seed 42 --output-dir /outputs/modern_architecture_32
python3 evaluation/clean_fid/evaluate.py --model modern_architecture_32
```

The evaluation compared 100 generated images with 166 skyscraper and stadium photographs in the external architecture subset. FID was **354.31983698750037** and KID was **0.2883797838936237**. [Dataset and scoring](../../../evaluation/clean_fid/README.md)
