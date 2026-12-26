# Bullerwins Wan2.2 I2V A14B Q3_K_S on MLU590

This image-to-video model uses two Q3_K_S experts for the high- and low-noise stages. The shared A100 graph generates 81 frames at 480 × 832 with 40 UniPC steps split evenly between the experts, CFG 5 and shift 5. The runner downloads the weights from Hugging Face and writes H.264 at 16 fps. [Checkpoint](https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF/tree/c95ab6c210a60ff915aa3f7cb0fa07300b0b2f36)

Example input · [bear.jpg](../../../models/bullerwins_wan22_i2v_a14b_q3_k_s/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/bullerwins_wan22_i2v_a14b_q3_k_s/run.sh \
  --image /workspace/tianyi/models/bullerwins_wan22_i2v_a14b_q3_k_s/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/bullerwins_wan22/sample.mp4
```

The 15-video VBench I2V mean was **0.895675** on MLU590 and **0.875258** on A100. The MLU590 run used one 80 GiB card. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model bullerwins_wan22_i2v_a14b_q3_k_s
```
