# NVIDIA Wan2.2 T2V A14B NVFP4 on MetaX C500

Wan2.2 generates video from text using two denoising experts. The C500
launcher uses the A100 loader to unpack NVIDIA's NVFP4 weights. It then
casts both experts to BF16, including their time embeddings and normalization
layers, to match the A100 evaluation run.
[Published weights](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4/tree/ac69f2655787c3af65e1756d001303cd4a4daa46)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE`, and place `HF_HOME` on a data volume. The loader
uses the Hugging Face cache for its temporary BF16 shards.

~~~sh
bash tianyi/platforms/MUXI_C500/nvidia_wan22_t2v_a14b_nvfp4/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
~~~

## Evaluation

The [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
generates 15 clips with seeds 42–56. Each clip has 81 frames at 832 × 480
and 16 fps. The GPU scorer averages all 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nvidia_wan22_t2v_a14b_nvfp4
~~~
