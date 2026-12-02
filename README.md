# 黄区验证指南 · Mammoth-1 like Qwen3.6-27B

目标是用自己训练的 Mammoth-1 like Qwen3.6-27B 权重，确认 Decisions 推理能跑通，并用同一权重、同一输入对比 `causal` 和 `block_bidi`。提交结果时附上 checkpoint 标识、Tokenizer 和模板来源、Marker 配置、运行环境版本与输入集标识。

## 1. 准备权重和环境

从 `model/Mammoth-1` 分支的仓库根目录运行。将下列路径换成黄区实际位置。模型目录应包含完整的 Hugging Face 格式权重和配置。若训练产物是 LoRA adapter，请先按训练项目的导出流程得到合并后的模型。Tokenizer 应与训练使用的版本一致。脚本要求 Transformers **5.14.1**、PyTorch 和 Accelerate。Ascend 上还需要对应的 torch-npu 和 CANN。脚本从本地目录加载权重和 Tokenizer。

```bash
export MODEL=/path/to/exported-checkpoint
export TOKENIZER=/path/to/training-tokenizer
export DEVICE=npu:0

python -m unittest discover -s tests -v
```

`batch_decisions.py` 的入口使用单设备。运行前确认目标卡可用 HBM 足够容纳约 54 GB BF16 权重和 Forward 开销。只有 32 GiB 单卡时，应记录资源限制。蓝区的原生权重四卡 TP 验证使用独立探针，当前 CLI 不接受 `torchrun` TP 参数。

## 2. 先跑 5 道 Choice 冒烟题

```bash
python batch_decisions.py \
  --model "$MODEL" --tokenizer "$TOKENIZER" --device "$DEVICE" \
  --input test_cases.jsonl --output smoke.jsonl \
  --mask-mode off causal block_bidi --debug --diagnose-leakage
```

正常应写出 **15 条主结果**，每题每模式一条。先检查 stderr 中每种模式的 `errors` 为 0，再查看 `smoke.jsonl`，确认以下信息：

- `prompt` 与 `input_ids` 在三个模式间一致，`block_boundary` 落在问题区开头，`readout_position` 指向 Prompt 最后一个 token。
- 三种模式的 `candidate_token_ids` 一致，模型只读 Prompt，标准答案从 `expected` 单独用于评估。候选概率之和约为 1，单选项 Confidence 为 1。
- `off` 与显式 `causal` 的候选 Logits 和概率应接近。蓝区排查发现默认 BF16 运行有重复波动，精度复测同时启用了 `HCCL_DETERMINISTIC=true`，并在初始化 NPU 和进程组前调用 `torch.use_deterministic_algorithms(True)`。如有差异，先用同一模式重复运行，记录基线波动。
- 模板、Marker 或候选标签校验失败时，查看对应行的 `error`。每个候选标签在实际答题位置应只追加一个 token，并保留完整的 Prompt token 前缀。诊断阶段的错误记录在 `diagnostic_error`。

三种模式使用相同的 eager Attention 和无 KV cache 的文本 Forward。`off` 使用模型原生因果规则，`causal` 传入显式 4D 因果 Mask，`block_bidi` 允许背景和问题各自双向可见，并允许问题读取背景。背景看不到问题。4D Mask 进入 Full Attention，GDN 继续使用原生因果递推。

Checkpoint 的单卡 Attention 检查也可单独运行：

```bash
DECISIONS_TEST_MODEL="$MODEL" DECISIONS_TEST_TOKENIZER="$TOKENIZER" \
DECISIONS_TEST_DEVICE="$DEVICE" \
  python -m unittest discover -s tests -p test_real_model.py -v
```

## 3. 用独立验证集评估训练权重

按 `test_cases.jsonl` 的格式准备 `heldout.jsonl`。每行给出 `state`、按题 ID 分组的 `questions`，以及题 ID 到真实候选名称的 `expected` 映射。先对照实际训练数据核对 Prompt 的题型措辞、模板、Marker 和候选标签。通过 `--chat-template` 传入训练模板文件（如需要），通过 `--system` 传入全局 system instruction（如训练使用）。默认使用最后一个 `Question:` 作为边界。若训练配置不同，可用 `BLOCK_BIDI_MARKER` 和 `BLOCK_BIDI_MARKER_OCCURRENCE` 覆盖。

```bash
python batch_decisions.py \
  --model "$MODEL" --tokenizer "$TOKENIZER" --device "$DEVICE" \
  --input heldout.jsonl --output checkpoint-reference.jsonl \
  --mask-mode causal block_bidi --debug --diagnose-leakage \
  2>checkpoint-summary.log
```

- 用 stderr 的汇总核对两种模式的 `labeled`、`errors` 和 `accuracy`。准确率分母为正常读出成功且有标准答案的题数。再按输入行与题 ID 配对，比较 `correct`、`probabilities`、`confidence`，并记录代表性错题。先确认两种模式使用了同一组有效样本。
- 对有标准答案且至少有两个候选的题，检查 `leakage_diagnostics` 中追加正确答案和追加错误答案的概率变化。读出位置保持固定。Causal 的变化应落在数值基线附近。Block-Bidi 对未来标签的敏感程度结合正常输入准确率及真实训练配置一起解释。
- 交付 `checkpoint-reference.jsonl`、`checkpoint-summary.log`、样本统计和运行配置。Debug 文件包含完整 Prompt，请放在黄区允许存放这些样本的位置。

手写 5 题用于验证链路，评估训练模型质量以独立验证集为准。Noul 和 Score 的训练格式需先用实际数据核对。已确认与回迁格式一致时，可用 `--allow-unverified-types` 实验。
