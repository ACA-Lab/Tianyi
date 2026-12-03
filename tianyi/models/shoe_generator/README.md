# Shoe Generator

Generate 128 × 128 RGB images with the FP32 U-Net and DDPM scheduler from the published checkpoint. The A100 run used 1,000 steps and one CUDA noise generator per image. [Checkpoint](https://huggingface.co/Apocalypse-19/shoe-generator/tree/2c2408be314647048f97691178487365c10df14b)

```sh
bash tianyi/models/shoe_generator/run.sh --seed 42 --output-dir /outputs/shoe_generator
python3 evaluation/clean_fid/evaluate.py --model shoe_generator
```

The evaluation compared 100 generated images with 300 distinct footwear photographs in the XuVV UT-Zappos test shard. FID was **182.10095731863785** and KID was **0.10923381409801136**. [Dataset and scoring](../../../evaluation/clean_fid/README.md)
