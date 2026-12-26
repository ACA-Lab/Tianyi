# IP-Adapter-Instruct on Ascend 910B

The runner downloads [IP-Adapter-Instruct](https://huggingface.co/CiaraRowles/IP-Adapter-Instruct), SDXL and the CLIP image encoder. Try it on the bundled room photo or score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```sh
tianyi/platforms/Ascend_910B/ip_adapter_instruct/run.sh \
  --image tianyi/models/ip_adapter_instruct/room.jpg --prompt "Change the wall color to blue" \
  --output /outputs/room.png

python3 -m evaluation.imgedit.evaluate_ascend910b --model ip_adapter_instruct
```
