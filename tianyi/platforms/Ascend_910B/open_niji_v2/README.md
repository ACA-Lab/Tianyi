# OpenNiji-V2 on Ascend 910B

[OpenNiji-V2](https://huggingface.co/ShoukanLabs/OpenNiji-V2/tree/0f080a619bd929385229d7009fe7c4a4a173bdf0) uses its embedded text encoder with the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14). The preset runs 50 PNDM steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/open_niji_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.73125**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model open_niji_v2
```
