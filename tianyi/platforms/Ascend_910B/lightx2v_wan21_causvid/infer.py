from tianyi.models.lightx2v_wan21_causvid import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def generate(checkpoint, negative_prompt, request):
    use_fp32()
    infer.generate(checkpoint, negative_prompt, request)


if __name__ == "__main__":
    infer.main(generate)
