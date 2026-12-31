# Bored Apes DDPM 128 on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/CCMat/ddpm-bored-apes-128) in 1,000 steps per image.

```bash
bash tianyi/platforms/Ascend_910B/ddpm_bored_apes_128/run.sh --seed 42 --output-dir /outputs/ddpm_bored_apes_128
```

Evaluate seeds 42–141 against 99 [Mutant Ape Yacht Club images](https://huggingface.co/datasets/huggingnft/mutant-ape-yacht-club) with Clean-FID on CPU.

```bash
python3 -m evaluation.mayc.evaluate_ascend910b --model ddpm_bored_apes_128
```
