"""Answer image questions with packed Qwen2.5-VL AWQ weights on MetaX C500."""

from awq.modules.linear import gemm

from tianyi.models.qwen25_vl_7b_awq import infer
from tianyi.models.qwen25_vl_7b_awq.infer import answer as answer
from tianyi.models.qwen25_vl_7b_awq.infer import checkpoint as checkpoint


def load(directory, device):
    # MetaX Triton cannot compile the AutoAWQ MMA kernel.
    gemm.TRITON_AVAILABLE = False
    return infer.load(directory, device)


if __name__ == "__main__":
    infer.main(load)
