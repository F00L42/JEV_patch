# 离线验证块内双向注意力对 Decisions 的影响

## Ministral 3 3B Instruct 2512 纯文本验证

在已安装 PyTorch、Accelerate 和 Transformers 5.14.1 的环境中，从仓库根目录运行。支持 Hugging Face `ministral3` 纯文本权重，也可以从含 `ministral3` 文本配置的 `mistral3` 目录加载语言模型。只实例化 `Ministral3ForCausalLM`，无需视觉编码器。使用完整或已合并的权重、训练时的 fast tokenizer 和聊天模板。若导出目录缺少 tokenizer，请单独指定。仅支持无滑窗的全注意力配置。

沿用 [Discussion #5 对应提交](https://github.com/F00L42/vllm-ascend/commit/6f19fffb116aaa6021ad275f608b7c9b221d6c92) 的首 token 读法。每题检查模板最后一个 token 是 `[/INST]`，且追加每个答案只增加一个独立 token。保留本仓库的 V2 Choice 格式和 A–Z 范围。默认按字符偏移在 `question:` 前分块。若训练明确使用 marker，官方 tokenizer 可用 `BLOCK_BIDI_MARKER='["question:\n"]'` 配合 `BLOCK_BIDI_BOUNDARY=marker`，单独编码冒号可能和题面分词不一致。

```bash
set -e
export HF_HUB_OFFLINE=1 BLOCK_BIDI_BOUNDARY=offset
TOKENIZER=/models/Ministral-3-3B-Instruct-2512-BF16
BASE=/models/Ministral-3-3B-Instruct-2512-BF16
TRAINED=/models/ministral-block-bidi-text
INPUT=test_cases.jsonl  # 正式评测换成带标签的独立测试集
DEVICE=cpu              # 昇腾环境安装 torch_npu 后可设为 npu:0
OUT="ministral-results-$(date +%Y%m%d-%H%M%S)"
mkdir "$OUT"
DECISIONS_MINISTRAL_TOKENIZER="$TOKENIZER" python -m unittest discover -s tests -v
for run in base trained; do
  model="$BASE"
  if [ "$run" = trained ]; then model="$TRAINED"; fi
  python batch_decisions.py --model "$model" --tokenizer "$TOKENIZER" \
    --input "$INPUT" --output "$OUT/$run.jsonl" --device "$DEVICE" \
    --dtype bfloat16 --deterministic --mask-mode off causal block_bidi \
    2>"$OUT/$run.log" || { cat "$OUT/$run.log"; exit 1; }
  tail -n 1 "$OUT/$run.log"
done
```

先确认各组 `errors=0`、`labeled` 与题数一致，并检查同一权重的 `off` 和 `causal` 是否一致。小样本可加 `--debug` 核对输入、边界、候选 ID 和 logits。固定权重比较 `block_bidi` 和 `causal` 可观察推理掩码的影响。固定掩码比较增训前后可观察训练带来的变化。要单独归因于块内双向增训，还需要同数据、同训练预算的 causal 增训对照组。仓库的 5 道手写题仅用于流程检查。

## 黄区快速验证训练后的 Qwen3.6-27B

你提供训练权重和几道题。Transformers 把同一份模型拆到四张 910B4 卡上，每道题用三种 Attention 规则各跑一次。最后得到一个 JSONL，里面有模型选了什么、每个选项的概率，以及模型比随机猜测有多确定。

## 1. 在宿主机为本轮验证建一个容器

从仓库根目录执行。把下面两个路径改成黄区的实际路径。权重目录需要能用 Hugging Face 的 `from_pretrained` 加载。若手头只有 LoRA adapter，先用训练项目的流程导出合并权重。Tokenizer 用训练时的版本，和权重放在同一个目录时，两个变量可以填相同路径。

同一轮调试可以复用容器。换 checkpoint、调整依赖或开始一轮需要留档的正式验证时，新建一个容器和结果目录。910B4 单卡有 32 GiB，本指南用 `TP=4` 加载 27B BF16 权重。

```bash
MODEL=/path/to/exported-checkpoint
TOKENIZER=/path/to/training-tokenizer
IMAGE=quay.io/ascend/vllm-ascend:v0.30.0-openeuler
NAME="mammoth-decisions-$(date +%Y%m%d-%H%M%S)"
OUT="$PWD/decisions-output/$NAME"

mkdir -p "$OUT"
npu-smi info
docker image inspect "$IMAGE" >/dev/null
```

Docker 显式映射八卡，创建时暂不选卡。这样同一个容器可以在两次验证之间切换卡组。权重、Tokenizer 和代码以只读方式挂载，结果写到宿主机的 `$OUT`。

```bash
docker run -dit --name "$NAME" --privileged --shm-size 8g \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e HCCL_DETERMINISTIC=true -e OMP_NUM_THREADS=2 \
  -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$PWD:/work:ro" -v "$MODEL:/weights:ro" \
  -v "$TOKENIZER:/tokenizer:ro" -v "$OUT:/results" \
  -w /work --entrypoint /bin/bash "$IMAGE"
```

## 2. 为这次启动选卡，再跑 5 道题

每次从宿主机进入容器运行验证时，用 `docker exec -e` 给这次 shell 和它启动的进程选卡。下面以物理卡 **4–7** 为例，先确认这些卡已分配给本次验证且有足够 HBM。进入容器后，四个进程使用逻辑卡 `0–3`。

```bash
npu-smi info
CARDS=4,5,6,7
docker exec -it -e ASCEND_RT_VISIBLE_DEVICES="$CARDS" "$NAME" /bin/bash
```

同一轮需要换卡时，等上一条 `torchrun` 结束，退出当前 shell。在宿主机把 `CARDS` 改为新分配的四张卡，再用同一条 `docker exec` 命令进入原容器。复跑时可换一个输出文件名以保留前一次结果。

需要 Python、PyTorch、torch-npu、CANN、**Transformers 5.14.1** 和 Accelerate。先检查版本和可见卡数。

```bash
python -c 'import torch, torch_npu, transformers; print("torch", torch.__version__, "torch-npu", torch_npu.__version__, "transformers", transformers.__version__, "NPUs", torch.npu.device_count()); assert transformers.__version__ == "5.14.1"; assert torch.npu.device_count() == 4'
python -c 'import accelerate; print(accelerate.__version__)'
```

蓝区实测镜像缺少 Accelerate。如果第二条报缺包，用黄区允许的软件源安装，或者把批准使用的 wheel 放到宿主机的 `$OUT` 后离线安装。换卡进入新 shell 后，已安装的依赖可以复用，每次只需重新执行下面的 `export PYTHONPATH=...`。

```bash
python -m pip install --no-deps --target /results/vendor accelerate==1.16.0
# 离线时用上一步的替代命令
# python -m pip install --no-index --no-deps --target /results/vendor /results/accelerate-1.16.0-py3-none-any.whl
export PYTHONPATH="/results/vendor${PYTHONPATH:+:$PYTHONPATH}"
```

可先在容器里运行 `DECISIONS_TEST_TOKENIZER=/tokenizer python -m unittest discover -s tests -v`。测试用两层小模型检查 Attention，另用挂载的 Tokenizer 核对 6 条样本，确保推理输入恰好停在完整对话的答案前一个 token。若训练使用自定义模板，请另外对照训练导出的 `input_ids` 和首个监督位置。

开始验证。四个进程合起来跑一份模型，每张卡负责一部分，只有 rank 0 写结果。确定性设置用于减少重复运行的数值波动。

```bash
set -o pipefail
python -m torch.distributed.run --standalone --nproc-per-node 4 batch_decisions.py \
  --tp --device npu --dtype bfloat16 --deterministic \
  --model /weights --tokenizer /tokenizer \
  --input test_cases.jsonl --output /results/smoke.jsonl \
  --mask-mode off causal block_bidi --debug \
  2>&1 | tee /results/smoke.log
```

跑通会生成 **15 行**，也就是 5 道题 × 3 种 Mask。日志尾部按模式输出 `labeled`、`correct`、`errors` 和 `accuracy`。先查退出码及每种模式的 `errors=0`。如果找不到问题边界、模板结尾不符，或答案标签在实际答题位置拆成多个 token，查看对应行的 `error`。若启动时报设备占用，还要核对现有容器的设备映射；`npu-smi` 没列出计算进程时，驱动仍可能报跨容器占用。

## 3. 看概率和 Confidence

```bash
wc -l /results/smoke.jsonl
python - <<'PY'
import json
with open("/results/smoke.jsonl", encoding="utf-8") as rows:
    for line in rows:
        row = json.loads(line)
        print(row["question_id"], row["mask_mode"], row.get("choice"),
              row.get("probabilities"), row.get("confidence"), row.get("error"))
PY
```

例如模型在两个选项里给“退款” 0.8、“咨询” 0.2，它会选“退款”。两选一的随机基线是 0.5，所以 Confidence 是 `(0.8 - 0.5) / (1 - 0.5) = 0.6`。候选概率应加起来约等于 1。只有一个候选时，Confidence 约定为 1。

脚本在最后一个 Prompt token 上读 A、B、C 等候选的 Logits，再用 FP32 算候选内的概率。正常推理只给背景、问题和选项。答案只用来判分。每题每种模式只做一次完整 Forward，关闭思考和缓存，不调用 generate。

| 模式 | 模型能看见什么 |
| --- | --- |
| `off` | Transformers 原生因果规则，每个 token 只看自己和前面。 |
| `causal` | 用显式 4D Mask 写出同样的规则，作为对照。 |
| `block_bidi` | 背景和问题各自双向可见。问题可以看背景，背景看不到问题。 |

三个模式的 Prompt、输入 IDs、读出位置和候选 IDs 应相同。对于同一道题，`off` 和 `causal` 的候选 Logits 应接近。规则更改发生在 Full Attention，GDN 继续使用原生因果递推。

## 4. 换成黄区独立验证集

把 `heldout.jsonl` 放到宿主机的 `$OUT`。每行一条 JSON，格式见 [真实训练样本](reference/sample.json) 和 [5 道手写 ESCI 题](test_cases.jsonl)。后者覆盖完全符合、可替代、配套和无关四类。训练样本可以用来核对输入，评估准确率请另选未参与训练的数据。

1. `messages` 可以有一条开头的 `system`，随后是一条 `user` 和可选的 `assistant`。脚本保留用户原文，只从 `criteria` 读取连续大写字母。样本用 A–D，脚本最多解析 A–Z，并在实际答题位置逐个检查单 token。题号取 `id`，缺省用行号。
2. 以花盆样本为例，模型看到 `state:` 和商品信息，再看到 `question:`、说明和四个选项。输入停在非思考前缀 `<|im_start|>assistant\n<think>\n\n</think>\n\n` 末尾。`assistant` 的 `B` 只写入 `expected`。省略这条消息也能得到概率。推理时序列只有背景、问题两块，无需训练时的答案块。
3. Choice 默认使用 `offset`，在用户原文里找唯一的 `\n\nquestion:\n  type: `，通过 [训练侧函数](reference/mask_boundary.py) 把 `q` 映射到 `block_boundary`（从 0 开始的首个问题 token）。请保留仓库的 `reference` 目录。训练插件默认 `marker`，黄区要核对实际启动参数。若训练按小写标记匹配，可在容器中执行 `export BLOCK_BIDI_BOUNDARY=marker BLOCK_BIDI_MARKER='question:' BLOCK_BIDI_MARKER_OCCURRENCE=last`。切回时执行 `export BLOCK_BIDI_BOUNDARY=offset`。边界错误会报错。
4. 仍支持 Decisions 的 `state`、`questions` 和可选的 `expected`。Choice 按选项顺序生成 `A: 名称: 描述`，结果按名称返回。需要逐字对齐时优先用 `messages`。如有自定义模板或系统提示，核对训练导出的 token IDs，按需指定 `--chat-template` 或 `--system`。

在容器内用同一权重跑两种 Mask。只检查花盆样本时，将输入路径换成 `reference/sample.json`，并给输出文件和日志换名，避免覆盖独立集结果。

```bash
set -o pipefail
python -m torch.distributed.run --standalone --nproc-per-node 4 batch_decisions.py \
  --tp --device npu --dtype bfloat16 --deterministic \
  --model /weights --tokenizer /tokenizer \
  --input /results/heldout.jsonl --output /results/checkpoint-reference.jsonl \
  --mask-mode causal block_bidi --debug \
  2>&1 | tee /results/checkpoint-summary.log
```

- 确认两个模式比较的是同一组有效题。按输入行和题 ID 配对，报告准确率、候选概率、Confidence 和典型错例。5 道手写题只检查链路，训练效果看独立集。
- 保存结果和日志，记录 checkpoint、Tokenizer、模板、Marker、输入集和环境版本。Debug 输出包含完整 Prompt，按黄区数据要求存放。Noul 和 Score 需先用训练数据核对格式，再用 `--allow-unverified-types` 试验。

本轮验证结束并确认结果写全后，退出容器 shell，在宿主机停止并删除容器。权重和结果都保存在宿主机，结果目录为 `$OUT`。

```bash
docker stop "$NAME" && docker rm "$NAME"
```

## 本轮验证记录

本地 Transformers 5.14.1、Qwen3.6 Tokenizer 和两层测试模型跑完 21 行（5 道手写题、花盆样本及其无标签版本，各 3 种模式）。花盆样本的 `block_boundary=150`、`input_tokens=265`、`readout_position=264`，A–D 对应 token ID 32–35。保留或删除判分标签时，同一模式的输入和候选 Logits 完全一致。小模型仅验证流程。

蓝区原生 Qwen3.6-27B 四卡复测为 `pending_remote`。黄区仍需核对实际 checkpoint 的训练模板、首个监督 token 和独立集准确率。
