# Qwen3.5-0.8B 中文意图识别

这是一个面向新手的完整意图识别项目，包含：

- 泄漏安全的数据校验和 train/validation/test 分组切分
- TF-IDF + LogisticRegression 简单基线
- Qwen3.5-0.8B 分类头训练
- Qwen3.5-0.8B LoRA 训练
- 温度校准、`unknown` 阈值、macro-F1 和混淆矩阵
- TF-IDF 与 Qwen 共用的预测接口
- Intel Arc XPU 环境检查和推理延迟测试

## 重要说明

CUDA 只适用于 NVIDIA 显卡。本项目在 Intel Arc B390 上使用 PyTorch XPU，不需要也不应安装 CUDA、bitsandbytes 或 FlashAttention。

仓库中的 `data/raw/intents.jsonl` 是用于验证程序的少量演示数据，不满足生产验收数据量。正式训练前需要扩充人工数据，并使用 `--production` 检查。

显卡驱动属于系统级变更，本项目不会自动安装。当前电脑检测到的驱动是 `32.0.101.8509`；建议先从 Intel 官方渠道升级到支持 B390 的较新 WHQL 驱动。

## 1. 初始化环境

在 PowerShell 中执行：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_env.ps1
.\.venv\Scripts\Activate.ps1
python scripts/check_environment.py --require-xpu
```

成功时应看到：

```json
{
  "xpu_available": true,
  "xpu_device": "Intel(R) Arc(TM) B390 GPU",
  "cuda_available": false
}
```

如果 `xpu_available` 是 `false`：

1. 更新 Intel 显卡驱动并重启。
2. 确认当前终端使用 `.venv\Scripts\python.exe`。
3. 重新运行 `python -m pip install -r requirements-xpu.txt`。

## 2. 数据格式

标签定义位于 `configs/intents.yaml`。原始数据位于 `data/raw/intents.jsonl`，每行一个 JSON：

```json
{"id":"u_000001","text":"查一下上海明天的天气","intent":"query_weather","group_id":"weather_seed_001","source":"human","language":"zh-CN"}
```

规则：

- 一个输入只标一个意图。
- 不明确、超范围或同时要求多个动作时标为 `unknown`。
- 同一句种子生成的改写必须使用相同 `group_id`。
- `synthetic` 数据只会进入训练集。
- validation/test 应由人工编写，不要用模型生成。
- 天气、时间等专用工具优先于 `search_web`。

## 3. 校验与切分

先用演示模式跑通：

```powershell
python scripts/validate_data.py
python scripts/split_data.py
```

数据准备完整后使用生产检查：

```powershell
python scripts/validate_data.py --production
python scripts/split_data.py --production
```

生产模式会检查每类数据量和 `unknown` 比例。切分结果写入 `data/processed/`，清单写入 `data/processed/manifest.json`。

## 4. 先训练简单基线

```powershell
python scripts/train_baseline.py
python scripts/predict.py "上海明天会下雨吗" --model outputs/baseline
```

模型与报告位于 `outputs/baseline/`。不要跳过此步骤：如果 Qwen 相比它没有至少提升 0.02 macro-F1，就应优先部署这个简单模型。

## 5. Qwen 训练

先只训练分类头，确认模型下载、XPU 前向和反向传播都正常：

```powershell
python scripts/download_model.py
python scripts/smoke_qwen.py --mode head --device xpu
python scripts/train_qwen.py --mode head --device xpu
```

模型权重约 1.63GB。下载脚本显示进度、支持断点续传，并在 Windows
网络环境中禁用可能静默卡住的 Xet 下载。训练脚本默认只读取本地缓存，
因此下载未完成时会立即报错，不会静默等待。

再进行 LoRA 正式实验：

```powershell
python scripts/train_qwen.py --mode lora --device xpu
```

默认参数在 `configs/train.yaml`。训练会：

- 冻结视觉编码器并检查不存在可训练视觉参数
- 默认使用 SDPA，首个前后向不兼容时回退到 eager
- 检测 NaN/Inf
- 按 validation macro-F1 提前停止
- 使用 validation 拟合温度和 `unknown` 阈值
- 最后只在 test 上做一次正式评估
- 首轮估算总训练时间，超过 12 小时就停止并建议改用云 GPU

如本地 XPU 的算子兼容性或速度不满足要求，可在 NVIDIA 云主机上安装对应 CUDA 版 PyTorch，然后执行同一训练脚本：

```bash
python scripts/train_qwen.py --mode lora --device cuda
```

不要在 Intel 本机安装 CUDA 版 PyTorch。

## 6. 推理、延迟和模型对比

```powershell
python scripts/predict.py "写一个 Python 快速排序" --model outputs/qwen-lora --device xpu
python scripts/benchmark_model.py --model outputs/qwen-lora --device xpu
python scripts/build_report.py
```

预测返回统一结构：

```json
{
  "intent": "generate_code",
  "confidence": 0.93,
  "is_unknown": false,
  "top_k": [
    {"intent": "generate_code", "score": 0.93}
  ],
  "model_version": "qwen35-intent-v1"
}
```

最终对比报告写入 `reports/modeling_report.json`。

## 7. Python 中调用

```python
from intent_classifier import IntentPredictor

predictor = IntentPredictor("outputs/qwen-lora", device="xpu")
result = predictor.predict("北京现在几点", top_k=3)
print(result)
```

## 8. 测试

```powershell
pytest
```

测试不会下载或训练 Qwen，只验证数据约束、切分防泄漏、校准、预测契约和 TF-IDF 端到端流程。
