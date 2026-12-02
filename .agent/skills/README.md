# Tianyi Skill 目录

本目录包含 Tianyi 整理的 [LightX2V 代码规范](lightx2v-code-style/SKILL.md)，以及从 ModelTC/LightX2V 引入的 29 个 Skill。每个 Skill 的入口都是 `SKILL.md`。上游版本固定为 `0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62`，采用 Apache-2.0 许可证。[上游目录](https://github.com/ModelTC/LightX2V/tree/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.agents/skills) · [许可证](../../LICENSE)

| 任务 | 入口 |
| --- | --- |
| 贡献代码、简化实现 | [贡献流程](contribute-code/SKILL.md) · [审查冗余代码](remove-ai-code-smell/SKILL.md) |
| 接入模型、编译与预热 | [新模型](support-new-model/SKILL.md) · [编译](support-model-compile/SKILL.md) · [预热](support-model-warmup/SKILL.md) |
| 管理显存与权重 | [CPU 权重卸载](support-cpu-block-offload/SKILL.md) · [连续块卸载](support-contiguous-block-offload/SKILL.md) · [静态块驻留](support-static-block-residency/SKILL.md) |
| 性能分析 | [采集模型模块](profile-model-module/SKILL.md) · [核心算子基准](benchmark-core-ops/SKILL.md) · [模块并行基准](benchmark-module-parallelism/SKILL.md) |
| Intel XPU 模型适配 | [接入指南](model-enable-intel-xpu/SKILL.md) · [模型移植](model-enable-intel-xpu/xpu-enable/SKILL.md) · [推理执行](model-enable-intel-xpu/xpu-exec/SKILL.md) |
| Intel XPU 内核 | [硬件与内核基础](lightx2v-kernel-skills/intel-xpu/kernel-basic-skills/) · [算子实现](lightx2v-kernel-skills/intel-xpu/kernel-specific-skills/) · [打包 Python wheel](lightx2v-kernel-skills/intel-xpu/integration-skills/sycl-esimd-to-python-wheel/SKILL.md) |

文档中以 `lightx2v/`、`tools/`、`scripts/` 开头的命令和源码路径以上游检出目录为工作目录。Tianyi 将指向这些文件的文档链接固定到上述提交，并修正了部分中英文跳转。随附的 Intel XPU 示例保留了构建资源，其中两份 Python 测试脚本按本仓库的 Ruff 配置重新排版。运行硬件示例时，按对应 Skill 准备工具链与设备。
