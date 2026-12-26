# CogVideoX Disney 4000 on MetaX C500

This LoRA adapts CogVideoX-5B to generate monochrome cartoon clips. It uses BF16, 50 DDIM steps, dynamic guidance and a LoRA scale of 0.5. The launcher downloads the base model and adapter on first use. [CogVideoX-5B][base] · [Disney 4000 LoRA][lora]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

~~~sh
tianyi/platforms/MUXI_C500/cogvideox_disney_4000/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

## Evaluation

The [VBench evaluation][evaluation] uses 15 frozen prompts and the same initial noise as A100. It generates clips with 49 frames at 480 × 320 and 8 fps. Follow the dataset guide to capture the noise, then run the evaluator.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 \
  --model cogvideox_disney_4000 --output-dir outputs/disney4000
~~~

The 16-dimension VBench mean was **0.60259** on C500 and **0.61220** on A100.

[base]: https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321
[lora]: https://huggingface.co/a-r-r-o-w/cogvideox-disney-adamw-4000-0.0003-constant/tree/b8ac6757c3b6e19d13ea10fe9d825b921bdaafe5
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
