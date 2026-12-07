"""Disable optional DeepSpeed imports in the ComfyUI restoration runtime."""

import sys

sys.modules["deepspeed"] = None
