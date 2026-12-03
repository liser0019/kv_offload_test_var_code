# GLM-5.2 TP8 Decode 测试手册

本文用于在单台 Atlas A5 上比较 **Decode 关闭 KV Offload** 与 **Decode 开启 TP 共享池 Offload**。八张卡全部给 Decode，两组依次运行。测试连接器在 Decode 本地构造 Prefill 阶段应交付的 KV，因此无需部署 Prefill 服务。

## 1. 分开验收容量和吞吐

| 验收项 | 怎么测 | 输出 |
| --- | --- | --- |
| 1M Decode 容量 | 两组分别用 batch 1 消费 1M 合成上下文并生成 token | 是否成功、失败阶段、已测最大成功长度 |
| 长上下文最大 batch | 固定一个两组都能运行的上下文和输出长度，逐档增加并行请求 | 两组各自的最大稳定 Decode batch |
| 长上下文 Decode TPS | 在同一上下文下，比较相同 batch 的 TPS，再比较两组各自有效批次的吞吐 | 同 batch 开销、容量提升及其对应的吞吐变化 |

这里的 TPS 是 **合成前缀条件下的 Decode 输出 token/s**。真实 Prefill、P/D 网络传输和完整请求的端到端 TPS 属于另一个测试口径。

## 2. 合成 Prefill 数据怎么构造

客户端和服务端分别构造两类数据。

- **客户端构造 prompt token IDs。** 压测脚本从固定种子生成指定长度的整数序列，直接作为 `prompt` 提交，跳过文本分词。开关组使用相同的 `--seed`、batch 和采样次序。
- **Decode 服务构造历史 KV。** `AscendDecodeBenchConnector` 向真实调度器申报整段前缀已由外部提供。调度器先按当前模式分配实际缓存块，连接器根据返回的各组 block table 填充 KV。填充完成后，各 TP worker 通知调度器，调度器重算最后一个输入 token 并开始生成。

```text
固定种子的 prompt token IDs
  → vLLM 为请求分配各组 KV 页
  → 连接器按逻辑页号生成并写入合成 MLA KV、Indexer KV
  → 所有 TP rank 报告 KV 就绪
  → GLM-5.2 正常执行 Decode
```

两组采用相同的 `SYNTHETIC_KV_SEED`。默认值为 `2026`，和客户端生成 token IDs 的种子是两个独立参数。连接器读取运行时分配好的张量形状、dtype 和 block table，按每批最多 64 个逻辑页生成数据。随机值取决于逻辑页位置和张量种类，与物理页号或 TP rank 无关。逻辑页 0、1、2 即使在两轮测试中分配到不同的物理页，写入的逻辑内容仍可复现。

| 数据 | 构造方式 | Offload 关闭 | Offload 开启 |
| --- | --- | --- | --- |
| 主 MLA K 和 RoPE 分量 | 有限、带位置变化的 BF16 随机值 | 各 rank 的设备 KV 张量 | TP0 写共享 Host 池，其余 rank 使用映射 |
| Indexer key | 按运行时 dtype 生成。INT8 路径取 `[-32, 31]` | 各 rank 的 Indexer HBM | 各 rank 的 Indexer HBM |
| Indexer scale | 当模型有独立 scale 张量时，填充正的小幅随机值 | 各 rank 的 Indexer HBM | 各 rank 的 Indexer HBM |

开启组中，Decode 仍运行生产路径的 Indexer、Plan、Host→Device KV 搬运、Attention 和 MTP。填充使用真实缓存块，占用实际 HBM 和 Host 内存。合成 KV 与 prompt 没有模型语义上的对应关系，生成内容、TopK 命中率和 MTP 接受率可能与真实请求不同。

## 3. 服务器路径和启动

当前 A5 服务器已保存可运行的源码副本和运行环境。下面用现有路径举例。换机器时将变量指向相应 checkout、runbook 和模型目录。

```bash
ROOT=/workspace/glm52_a5_shared_w90AhM
RUNBOOK="$ROOT/glm52_a5_pd_runbook"
SRC="$ROOT/synthetic-decode-verified.G0eQWs/source"
TOOLS="$SRC/tools/a5_tp_shared_kv"
MODEL=/data/weight/GLM-5.2-w4a4c8-mxfp4
DEVICES=0,1,2,3,4,5,6,7
OUT=$(mktemp -d "$ROOT/tp8-decode-bench.XXXXXX")

npu-smi info | tee "$OUT/npu-before.log"
free -h | tee "$OUT/host-memory.log"
df -h /dev/shm | tee "$OUT/shm.log"
test -f "$MODEL/config.json"
test -f "$TOOLS/start-decode-bench.sh"
```

TP 等于 `DEVICES` 中的卡数。上方卡号仅用于八卡均已分配给本轮的情况。比较两组时固定模型权重、卡号和顺序、运行库、图模式、MTP3、块长 128、采样设置、随机种子和 HBM 预算。脚本已关闭 prefix caching，且开启组明确设置 `keep_device_kv_cache=false`。服务只监听本机。

两种模式分别在前台启动，使用另一个终端运行客户端。保存日志后用 Ctrl+C 关闭本轮服务，确认本轮进程已退出再切换模式。两个终端使用同一个 `OUT`。

```bash
# 按测试项替换 MODE、TAG、CONTEXT、MAX_BATCH 和 HOST_GIB
MODE=off
TAG=smoke
CONTEXT=4096
MAX_BATCH=4
HOST_GIB=8

set -o pipefail
DECODE_EXECUTION=graph HTTP_PORT=18050 MAX_MODEL_LEN="$CONTEXT" MAX_NUM_SEQS="$MAX_BATCH" \
  MAX_BATCHED_TOKENS=512 GPU_MEMORY_UTILIZATION=0.85 \
  HOST_POOL_GB="$HOST_GIB" SYNTHETIC_KV_SEED=2026 \
  bash "$TOOLS/start-decode-bench.sh" "$MODE" "$RUNBOOK" "$DEVICES" "$MODEL" \
  2>&1 | tee "$OUT/$TAG-$MODE-service.log"
```


通过 `MTP_TOKENS` 可测试 0、1、3、7。脚本按 query width `MTP_TOKENS + 1` 自动设置捕获尺寸，并选择 4096、4096、8192、16384 个稀疏缓存槽。MTP0 不添加 speculative config，其余值添加对应的 MTP speculative config。

启动脚本默认使用 `FULL_DECODE_ONLY`，强制设置 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`，并为当前 MTP3 路径捕获 4、8、16、32、64 个 Decode query 的图，对应 batch 1、2、4、8、16。配置层也会拒绝 Breakable Graph，避免实际拆分和日志口径不一致。`DECODE_EXECUTION=eager` 可用于复现早期结果或检查图模式差异。两组都要检查服务日志中的捕获信息，并在有真实 Decode 请求后确认出现 `Replaying aclgraph`。若通过 `DECODE_COMPILATION_CONFIG` 修改捕获尺寸，新的尺寸必须覆盖所测 batch 在 MTP 下的目标 Decode query 宽度。

`HOST_POOL_GB` 是开启组的 Host 预算。8 GiB 只用于短上下文例子。长上下文运行前，按参与卸载的层数和目标 batch 估算预算，并核对 Host 可用内存及 `/dev/shm` 可用空间。以 BF16 的 512 维 MLA 分量和 64 维 RoPE 分量为例，每层每 token 约 `(512 + 64) × 2 = 1152` 字节。若有 79 层参与，batch 1 的 1,048,576 token 单是主 KV 就约 88.9 GiB。实际预算还要考虑页对齐、运行时开销和设备侧保留的 Indexer KV，最终以两组启动日志分到的块数为准。共享池在一个 TP 组内只有一份主 KV backing allocation。

服务健康后，先跑一轮短请求。首次迁移到新机器时，这一步可先用减层权重和两张卡。

```bash
curl -fsS http://127.0.0.1:18050/health
"$RUNBOOK/env/bin/python" "$TOOLS/benchmark_decode.py" \
  --prompt-tokens 3072 --output-tokens 32768 --batches 1 4 \
  --warmup 1 --repeat 2 --output "$OUT/smoke-$MODE.json"
```

开启组服务日志应出现 `TP-shared Host pool` 和 `SparseKVJointLru`。TP0 的 `requested_backing_bytes` 大于零，其余 rank 为零。两组都应有 `Ascend synthetic KV ready`，并核对日志中的总填充 token 数。关闭组启动参数应显示 `sparse_kv_offload_config.enabled=false`。

## 4. 单独测试 1M Decode 容量

1M 统一按 **1,048,576 个输入加输出 token** 计算。输出使用 32K，因此用 `1,015,808` 个 prompt token 加 `32,768` 个输出 token，并将 `MAX_MODEL_LEN` 设为 `1048576`。两组都用 `TAG=capacity1m`、`CONTEXT=1048576`、`MAX_BATCH=1` 启动。开启组的 `HOST_GIB` 使用上一步核定的预算。

在客户端终端执行一次请求，检查精确的输入、输出和完成状态。容量验收只需要请求成功，直接用下面的非流式请求即可。开关组各跑一次并保留各自响应。

```bash
"$RUNBOOK/env/bin/python" - "$OUT/capacity1m-$MODE.json" <<'PY'
import json
import random
import sys
from pathlib import Path

import requests

prompt_len, output_len = 1_015_808, 32_768
rng = random.Random(2026)
response = requests.post(
    "http://127.0.0.1:18050/v1/completions",
    json={
        "model": "decode-bench",
        "prompt": [rng.randrange(1000, 12000) for _ in range(prompt_len)],
        "max_tokens": output_len,
        "temperature": 0,
        "ignore_eos": True,
        "detokenize": False,
        "stream": False,
    },
    timeout=(10, 1800),
)
Path(sys.argv[1]).write_bytes(response.content)
response.raise_for_status()
result = response.json()
usage = result["usage"]
assert usage["prompt_tokens"] == prompt_len, usage
assert usage["completion_tokens"] == output_len, usage
assert result["choices"][0]["finish_reason"] == "length", result["choices"]
print(usage)
PY
```

通过条件是服务启动成功、请求返回成功、输入和输出 token 数符合要求，并且日志证实前缀已填入。若 1M 失败，保留失败位置和错误日志。可先用 512K、768K、896K 缩小范围，再细测边界。每次缩短时同时调整 `MAX_MODEL_LEN` 和 prompt 长度，继续为输出保留 32K token。报告最大**实测成功**长度和最近的失败长度。

失败需要分清发生在哪一步。

| 失败位置 | 如何记录 |
| --- | --- |
| 权重加载、HCCL 或 Gloo 初始化失败 | 部署失败，记录出错 rank 和资源状态 |
| 模型配置拒绝上下文长度 | 记录模型或 RoPE 配置上限 |
| KV 预算不足、Host 池分配或映射失败 | 记录 HBM、Host、共享内存和分配的块数 |
| 合成 KV 写入或 Decode kernel 失败 | 记录阶段、异常和设备日志 |

只有确认容量相关的失败原因后，才把它用于比较 Offload 开关的容量差异。

## 5. 测最大 batch 和 Decode TPS

先选一个两组都能跑的长上下文，例如 100K 输入（102,400 token），固定输出 32K。设置 `TAG=tps100k`，`CONTEXT=135168`，即 `102400 + 32768`。将 `MAX_BATCH` 设到这轮计划验证的上限，并核对 `MAX_BATCHED_TOKENS` 足以容纳该 batch 的 Decode 调度。否则会先触到服务配置上限。

建议先试 batch 1、2、4、8、16。通过后再扩大或在最后通过与首次失败之间细测。每档单独运行，较大档失败时仍能保留之前的 JSON。

```bash
for B in 1 2 4 8 16; do
  if ! "$RUNBOOK/env/bin/python" "$TOOLS/benchmark_decode.py" \
    --prompt-tokens 102400 --output-tokens 32768 --trim-tokens 8 \
    --batches "$B" --warmup 2 --repeat 5 --seed 2026 \
    --timeout 600 --output "$OUT/tps100k-$MODE-batch$B.json" \
    > "$OUT/tps100k-$MODE-batch$B-client.log" 2>&1; then
    echo "Batch $B failed. See the client and service logs in $OUT."
    break
  fi
done
```

- **稳定 batch**要求该档全部请求足量输出、无抢占、无超时，并形成共同 Decode 窗口。正式采样可同时记录服务端 `vllm:num_requests_running`，核对活跃序列数。客户端发出的并发数与服务端实际同时处理的序列数分别记录。
- **计时窗口**从最后一条请求达到前 8 个输出 token 后开始，到第一条请求发出最后一批 token 时结束。TPS 等于该窗口内所有请求实际发出的输出 token 数除以窗口墙钟秒数。脚本按流式 token ID 计数，支持 MTP 一次返回多个 token。
- **结果对照**先在相同 batch 比较 Offload 开关，再比较两组各自的最大稳定 batch 和有效档位内的最高 TPS。若最高 TPS 出现在比最大稳定 batch 更小的档位，分别报告。用 `开 / 关 - 1` 计算相对吞吐变化，同时注明采用的 batch。
- **留存证据**保存每波 JSON、启动配置、KV 块数、MTP draft/accept 计数和设备占用日志。共用机器时可交换两组执行顺序做一次复测。

## 6. 已验证结果与可汇报范围

图模式验收保存在服务器 `/workspace/glm52_a5_shared_w90AhM/synthetic-decode-verified.G0eQWs/`。A5 NPU0／1、TP2、减层 GLM-5.2、MTP3 的开关两组完成了 `FULL_DECODE_ONLY` 捕获和回放，覆盖 batch 1 和 4。输入为 3,072 个合成 token，每个请求输出 32 token。10 条正式请求的输出 token 指纹与此前 eager 开启组一致。

同一对卡、同一份合成输入下，`FULL_DECODE_ONLY` 开关两组的正式结果为：

| Batch | 关闭 Offload | 开启 Offload | 开启相对关闭 |
| ---: | ---: | ---: | ---: |
| 1 | 63.350 token/s | 43.454 token/s | -31.4% |
| 4 | 250.929 token/s | 161.267 token/s | -35.7% |

两组均出现 `Capturing CUDA graphs (decode, FULL)` 和 `Replaying aclgraph`，正式样本零抢占；最终日志中不再出现 `aten::_assert_async.msg` 的 CPU 回退警告。短前缀下两组都能容纳相同 batch，共享池节省的 HBM 不能转换成更多并行序列。因此这批数据仍用于图模式链路验收；是否产生吞吐收益，要在长上下文中比较关闭组的容量上限与开启组随 batch 增加后的总 TPS。

早期 eager 验收为 A5 NPU4／7、TP2、减层 GLM-5.2、MTP3、3,072 个合成输入 token、32 个输出 token。开关两组完成了 batch 1 和 4、每档两轮，零抢占。报告保存在服务器 `/workspace/glm52_a5_shared_w90AhM/synthetic-decode-pair.t7ISNP/report.md`。

| Batch | 关闭 Offload | 开启 Offload |
| ---: | ---: | ---: |
| 1 | 44.749 token/s | 14.978 token/s |
| 4 | 177.504 token/s | 55.489 token/s |

这次是共享卡上的工具验收。合成前缀下 MTP 几乎没有接受 draft，配对请求中 5／10 的输出 token 序列相同。全量 TP8、1M 可运行性、最大稳定 batch 和正式吞吐仍待测。

### TP8 完整模型验收

完整 `GLM-5.2-w4a4c8-mxfp4` 已在 NPU0–7、TP8 上完成共享池开启组验收：

- 8 个 rank 都选择了 `FULL_DECODE_ONLY`。
- 权重加载约 172 秒，单 rank 约 50.54 GB。
- 8 个 rank 完成共享池元数据初始化，仅 TP0 申请主 KV backing allocation。
- 主 MLA 合成 KV 写入共享 Host 池，Indexer KV 写入各 rank HBM。
- 日志出现 `Graph capturing finished` 和 `Replaying aclgraph`，没有 `aten::_assert_async.msg` CPU 回退。
- 3,072 token 合成前缀、32 token 输出、batch 1 请求完成；Decode 窗口为 23.266 token/s，零抢占。

完整模型关闭 Offload 的同配置复跑在权重加载前被系统终止，没有形成有效 TPS 样本。因此 TP8 当前确认的是共享池开启、图捕获和真实请求链路可用；TP8 开关性能比较和 1M 容量仍待补测。

报结果时保留两种口径。合成前缀可以验证 **Decode 能否处理指定上下文**，并比较 **Decode 输出 TPS**。验证“1M 端到端可推理”与“端到端吞吐提升 30%”时，需要用真实 Prefill 生成的 KV 跑 P/D 请求，并计入 Prefill、P/D 传输和整个请求耗时。
