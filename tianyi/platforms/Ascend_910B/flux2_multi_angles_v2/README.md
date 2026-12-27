# FLUX.2 Multi-Angles LoRA v2 on Ascend 910B

Accept the [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) terms and sign in to Hugging Face. The runner downloads the [72-pose LoRA](https://huggingface.co/lovis93/Flux-2-Multi-Angles-LoRA-v2) and resizes the input to 512 × 512.

Place `input.jpg` in `outputs/`. The second command runs all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```sh
bash tianyi/platforms/Ascend_910B/flux2_multi_angles_v2/run.sh --image /outputs/input.jpg --prompt 'Show the subject from the left.' --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_multi_angles_v2
```
