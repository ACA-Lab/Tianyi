# Ceyda Butterfly GAN on MLU590

This LightweightGAN checkpoint produces 512 × 512 butterfly images. The launcher downloads the pinned FP32 generator and uses the archived approximation of CUDA's 256-value noise draw for the given seed. [Checkpoint](https://huggingface.co/ceyda/butterfly_cropped_uniq1K_512/tree/3de0a5868dd44dc17e98375ecdc79ca4b83be95d)

## Inference

```sh
bash tianyi/platforms/MLU_590/ceyda_butterfly_gan/run.sh --seed 42 --count 1 --output-dir /outputs/ceyda_butterfly_gan
```

## Evaluation

```sh
python3 evaluation/butterfly/evaluate_MLU590.py --model ceyda_butterfly_gan
```

The archived Clean-FID was 191.163918 on MLU590 and 191.134698 on A100. The evaluation compares 100 generated images with the same 70 test specimens. [Reference set](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill/tree/1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c)
