# LTX-Video 0.9 2B BF16

The MayensGuds checkpoint contains the LTXV transformer and VideoVAE0. A separate T5-XXL encoder supplies text conditioning. The archived run loaded the BF16 checkpoint on one A100. [Checkpoint](https://huggingface.co/MayensGuds/ltx-video-quants/tree/75ce09b14a9b221c198b2493c9766d6f0a739811) · [T5-XXL](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

Example input · [input.jpg](input.jpg)

```sh
bash tianyi/models/ltx_video_quants_bf16/run.sh --image /workspace/tianyi/models/ltx_video_quants_bf16/input.jpg --prompt "A brown bear in the water with a fish in its mouth." --seed 42 --output /outputs/ltx_video_quants_bf16/sample.mp4
```

Run `M001245-i2v-01` generated 97 frames at 512 × 768 and 25 fps for each of the 15 frozen image–prompt pairs. The sampler used 30 Euler steps and guidance 3. All 15 videos decoded. The mean across the 10 VBench-I2V dimensions was **0.7197244294501943**, reported as a 97-frame proxy for the 16-frame benchmark. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_video_quants_bf16
```
