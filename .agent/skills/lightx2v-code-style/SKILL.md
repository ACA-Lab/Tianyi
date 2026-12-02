---
name: lightx2v-code-style
description: 为 ModelTC/LightX2V 编写或审查代码时使用。覆盖 Python 格式与导入、配置和请求边界、模型与设备后端注册，以及仓库的交付检查。也适用于明确要求沿用 LightX2V 规范的改动。
---

# LightX2V 代码贡献规范

本指南依据上游 `main` 的提交 `0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62`。在其他分支工作时，以该分支检入的配置和贡献指南为准。[官方贡献指南](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.agents/skills/contribute-code/SKILL_ZH.md)

## 写代码和审查改动

- **从调用方确定输入。** 先查谁构造配置、哪些值能到达当前函数。必填项用 `config[key]`，可选项用 `config.get(key, default)`，默认值与省略该字段时的既有行为一致。删除调用方无法产生的类型分支和重复回退。保留能阻止静默算错、下标越界或资源泄漏的检查。注释解释难以从代码读出的约束。[上游代码简化指南](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.agents/skills/remove-ai-code-smell/SKILL.md)
- **把请求校验放在入口。** 固定部署参数放启动 JSON 顶层，可被请求覆盖的默认值放 `request_defaults`。CLI 与 HTTP 共用同一份请求字段定义。`BaseRunner.prepare_request()` 将 `None` 视为未传，保留显式的 `0`、`False` 和空容器，并按任务校验字段。例如，调用方传 `seed=0` 时，`run_request()` 仍会设置随机种子。审查默认值时特别留意 `value or default` 会吞掉这些值。[配置合并](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/lightx2v/utils/set_config.py#L40-L55) · [请求处理源码](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/lightx2v/models/runners/base_runner.py#L139-L169)
- **沿用所在模块的命名与接口。** 源码中 runner 类采用 `QwenImageRunner` 这样的类名，函数采用 `build_runner`，注册键采用 `qwen_image`。新增变体时先查同族实现，复用已有组件，只实现权重布局、条件输入或采样行为的实际差异。[Qwen runner](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/lightx2v/models/runners/qwen_image/qwen_image_runner.py#L68-L71) · [runner 工厂](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/lightx2v/models/runners/runner_factory.py#L9-L27)

## Python 格式与仓库检查

| 项目 | 在 LightX2V 中的做法 |
|---|---|
| 格式 | 交给 Ruff。配置以 Python 3.11 语法为目标，缩进宽度为 4，格式化目标行宽为 200。包声明支持 Python 3.10 起，涉及兼容性的改动同时看 `requires-python`。 |
| 导入 | Ruff 的 `I` 规则负责排序，区分大小写，`lightx2v` 按第一方包处理。显式启用 `F401` 检查未使用的导入，`__init__.py` 有文件级例外，允许保留 API 重导出。 |
| 生效范围 | 根 Ruff 配置排除 `lightx2v_kernel`，并为 `cookbook`、`docs` 设置部分例外。修改这些目录时先看对应子项目配置。 |
| 其他钩子 | 检查 YAML、TOML、JSON 语法，文件名大小写冲突、合并标记、调试语句，以及新增文件大小（`--maxkb=3000`）。清理行尾空格和文件末尾时，对 `lightx2v_rl/patches/` 下的 `.patch` 文件沿用仓库例外，保留补丁上下文。 |

具体规则和例外由版本库配置决定。该版本的 pre-commit 固定使用 Ruff `v0.11.0`，先执行可自动修复的 lint，再执行格式化。[pyproject.toml](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/pyproject.toml) · [pre-commit 配置](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.pre-commit-config.yaml)

## 接入设备或模型时

- **设备后端。** 共享接口和推理流程放在 `lightx2v`。非 NVIDIA 平台特有的依赖、算子和能力探测尽量放在 `lightx2v_platform`，通过现有注册接口提供给公共代码。例如，Intel XPU 在设备模块内探测 `torch.xpu`，再以 `@PLATFORM_DEVICE_REGISTER("intel_xpu")` 注册设备类。[Intel XPU 实现](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/lightx2v_platform/base/intel_xpu.py#L18-L25)
- **注册模型。** 在 `RUNNER_MODULES` 添加 `ModelEntry`，用 `@RUNNER_REGISTER` 注册 runner，在同目录的 `request_spec.py` 声明 `SPECS`。三处对齐同一个 `model_cls`。保持请求规格、配置加载器及父包的 `__init__.py` 轻量，使 CLI 的 `--help` 只读取配置和元数据。[注册表](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/lightx2v/models/runners/registry.py) · [上游接入指南](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.agents/skills/support-new-model/SKILL.md)
- **完整新模型的交付。** 上游要求正式推理路径支持 CPU 权重卸载、单请求多设备并行、`torch.compile` 和启动预热。给已有模型新增任务时，复用或适配这些能力。量化与缓存按任务需要接入。用相同权重、输入、精度和初始噪声（如适用）与上游比对，记录实际运行的配置及输出。配套提供可运行的 CLI 和服务端示例、中英 README。设备或权重不足时，列出尚待实测的组合及复现命令。[新模型交付与验证细则](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.agents/skills/support-new-model/SKILL_ZH.md)

## 交付前

1. 对改动涉及的行为运行针对性验证。保留用于防止回归的正式测试，清理本次仅为中间调试添加的临时文件，用 `git status --short` 核对暂存区和未跟踪文件。[上游贡献指南](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.agents/skills/contribute-code/SKILL.md) · [正式回归测试示例](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/tests/test_fp8_f16_accum_checkpoint_policy.py)
2. 在 **LightX2V 仓库根目录**执行 `pre-commit run --all-files`。缺少工具时先运行 `pip install ruff pre-commit`。审阅自动修改的 diff，修复余下问题，再运行同一条全量命令直至通过。PR 和推送至 `main` 时，GitHub Actions 的 lint 工作流也会在 Python 3.11 下执行该命令。[CI 工作流](https://github.com/ModelTC/LightX2V/blob/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/.github/workflows/lint.yml)
