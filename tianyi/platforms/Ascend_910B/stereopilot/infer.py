"""Generate the second camera view with StereoPilot on Ascend 910B."""

from tianyi.models.stereopilot.infer import generate, read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    config, requests = read_requests()
    use_fp32()
    generate(config, requests, device="npu:0")
