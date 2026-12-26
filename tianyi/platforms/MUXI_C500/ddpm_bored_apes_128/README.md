# Bored Apes DDPM 128 on MetaX C500

Bored Apes DDPM generates 128 × 128 RGB ape avatars without a text prompt. Both platforms load the same FP32 checkpoint and run the published DDPM scheduler for 1,000 steps. The C500 launcher enables the A100-compatible random generator used during validation. [Published checkpoint](https://huggingface.co/CCMat/ddpm-bored-apes-128/tree/25c5669747c59291293639b95787542ec9283d45)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the weights and writes numbered PNGs to the output directory.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_bored_apes_128/run.sh --seed 42 --count 1 --output-dir /outputs/apes
```

The [MAYC evaluation](../../../../evaluation/mayc/README.md) compares images from seeds 42 through 141 against 99 fixed images from the Mutant Ape Yacht Club dataset. With the same CPU scorer, FID was 112.0330 for the archived C500 samples and 112.1229 for the archived A100 samples. [MAYC dataset](https://huggingface.co/datasets/huggingnft/mutant-ape-yacht-club/tree/8495090e5604bf7070abe230cb59090e24ab25ae)

```sh
python3 -m evaluation.mayc.evaluate_MUXIC500
```
