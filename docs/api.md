<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# API 与运行时

`ascend_deepep.ElasticBuffer` 提供 V2 dispatch/combine。高吞吐（HT）和低时延（LL）使用相同方法，输入、权重、布局及路径选择见 [Elastic 接口](elastic.md)。本页说明核心 `ascend_deepep` 的公共对象、初始化、资源生命周期和兼容范围。MegaMoE 的 `SymmBuffer/StoreGroup` 和 EpGmmFused 的 UDMA 域使用独立接口，分别见 [MegaMoE](../experiments/megamoe/README.md)与 [EpGmmFused](../experiments/ep_gmm_fused/README.md)。

下文初始化方式与算子参数限制描述 Mesh+Clos 路径；公共对象表注明后端差异。新增 Clos V1/V2、自动选择和使用方式见
[机型后端说明](machine_backends.md)，不能把 Mesh+Clos 的限制套到 Clos 路径。

## 公共对象

| 对象 | 导入路径 | 用途 |
| --- | --- | --- |
| `ElasticBuffer`、`EPHandle` | `ascend_deepep`、`ascend_deepep.buffers`、`ascend_deepep.buffers.elastic` | V2 通信资源、dispatch/combine 及配对路由信息 |
| `Buffer` | `ascend_deepep`、`ascend_deepep.buffers`、`ascend_deepep.buffers.legacy` | 按机型选择 V1 后端；Clos/CARD 支持高吞吐 dispatch/combine，Mesh+Clos 仅支持资源构造、通信流、事件与销毁 |
| `Config` | `ascend_deepep` | Clos V1 的核数、分块配置与容量查询，默认 32 AIV；不表示 Mesh+Clos 已支持 V1 通信 |
| `EventHandle`、`EventOverlap` | `ascend_deepep`、`ascend_deepep.utils`、`ascend_deepep.utils.event` | 记录 NPU 事件、建立流依赖和保留相关 Tensor |
| `permute`、`unpermute`、`PermuteHandle` | `ascend_deepep` | 本地专家展开、聚合与可复用映射，不要求构造 Buffer 或初始化通信组 |

同一对象的不同导入路径指向同一个类。普通 `import ascend_deepep` 不加载 Torch、torch_npu 或原生扩展；通信运行时调用按需加载当前安装目录的扩展并校验 SHMEM 库身份。普通导入成功不表示运行环境、算法或设备验证通过。

### 公共事件与后端兼容

Mesh+Clos 和 CLOS 共用 `ascend_deepep.EventHandle`、`ascend_deepep.EventOverlap`。旧的
`ascend_deepep.backends.direct.event` 路径仅转发相同的类，返回事件也可使用公共类型进行检查。
`EventHandle()` 记录当前流；`EventHandle(stream)` 记录指定的同设备 NPU 流。
事件操作只加载 Torch/torch_npu，不要求加载某个通信后端的原生扩展。

V1 的 `previous_event` 使用 `EventOverlap`，V2 使用 `EventHandle`；统一类型不改变两者的
参数约定。`EventOverlap()` / `EventOverlap(None)` 与官方一样允许构造，空包装退出
`with` 时不等待，显式 `current_stream_wait()` / `wait()` 则触发断言。构造器不对非空
事件做额外类型限制，等待时调用其 `current_stream_wait()` 方法。

Mesh+Clos 与 Direct 的同步调用均先建立计算流依赖，再返回 `event=None` 的包装；异步调用返回
有效事件。hook 成功执行一次后清除，等待返回 hook 的结果。`release_handle=True`
清除事件与内部资源，但保留用户传入的 `extra_tensors`，与官方保持一致。NPU Tensor
的生产/消费流登记和后端资源保活作为内部适配保留，不改变这些公共语义。

## 独立 permute / unpermute

两者使用 Direct 本地 kernel，由 Host 异步提交到调用方当前 NPU 流。运行需要安装原生
Host/kernel 及其动态库依赖，可以独立于 SHMEM 和通信流调用。`num_sms=0` 默认使用当前设备
可用且当前编译目标支持的全部 AIV，也可传入合法的偶数核数。

```python
import torch
import torch_npu
from ascend_deepep import permute, unpermute

torch.npu.set_device(0)
x = torch.ones((3, 2816), device="npu", dtype=torch.bfloat16)
routes = torch.tensor([[0, 1], [1, -1], [0, -1]], device="npu", dtype=torch.int64)
# counts 是每个本地专家的对齐后容量，来自调用方；接口不从 NPU 回读计数。
expert_x, expert_weights, layout = permute(x, routes, [2, 2])
# expert_x 可送入本地专家计算。聚合返回连续 [3, 2816]，第 0 行有两份贡献。
token_x, route_values = unpermute(expert_x, handle=layout)
# 不需要 PermuteHandle 时可直接传 int32 [tokens, topk] 映射；-1 表示无效路由。
token_x, _ = unpermute(expert_x, layout.recv_to_expanded_idx, num_sms=8)
```

`permute` 返回 `(expert_x, expert_weights, layout)`；输入也可为 `(payload, scales)`，
此时第一个返回值也是二元组。`topk_idx` 必须是本地专家编号，`-1` 为无效槽位；
`num_tokens_per_expert` 是 Host 整数列表，各项必须与路由及 `expert_alignment` 一致。
对齐 padding 内容未定义，不应参与计算。相同 token 顺序及路由可调用
`permute(new_x, handle=layout)` 复用映射，不能同时传入新路由或计数。

`unpermute` 返回 `(token_x, route_values)`：可选 `topk_weights` 是一维 FP32 的展开行权重，
会乘入 payload；可选 `expanded_values` 仅按映射回收为 `[tokens, topk]`，不乘入 payload。
无权单来源行保持原始位模式，空路由行清零，多来源按原路由次序以 FP32 累加后转换。
所有输出行均物化，不依赖 Buffer、rank prefix、single-source 表或通信 handle。

跨流时显式建立 event 依赖；算子内部登记输入存储在执行流上的使用，输出由当前流分配：

```python
producer = torch.npu.current_stream()
ready = torch.npu.Event()
ready.record(producer)
local_stream = torch.npu.Stream()
with torch.npu.stream(local_stream):
    ready.wait()
    expert_x, _, layout = permute(x, routes, [2, 2])
    token_x, _ = unpermute(expert_x, handle=layout)
    done = torch.npu.Event()
    done.record()
done.wait(producer)
token_x.record_stream(producer)  # 后续在 producer 流消费
```

V2 `dispatch(..., do_expand=True)` 在通信流上提交 permute，展开输出和专家前缀在对应的
设备任务完成后就绪。异步调用返回的事件可用于在消费流上建立依赖。使用展开 handle 的 V2
combine 先完整生成连续 unpermute 输出，再使用普通 combine 发送布局。Buffer 成员方法同样
使用 `permute()` 和 `unpermute()`，沿用各自的流与事件约定。单卡精度及跨流生命周期检查：
`python tests/clos/source/check_token_layout.py --device 0`。

## 初始化与资源

调用方先设置当前 NPU。传入 EP 进程组时，每次构造使用组内交换的新 SHMEM UID。Mesh+Clos 的显式 `rank/world_size` 方式使用 `DEEPEP_SHMEM_ENDPOINT=tcp://<IPv4>:<port>`；端口范围为 1024～65535，应为作业独占且未占用，多机时地址须可达。Direct 后端也可通过 `shmem_ip_port` 显式指定 endpoint。

### 显式 rank/world_size

当前 HT `test_dispatch.py`、`test_combine.py` 使用此方式：`group=None, rank=rank, world_size=ep_size`。Buffer 直接以显式身份初始化 SHMEM，无需创建 Gloo/HCCL 进程组。

`group=None` 时必须提供 `rank/world_size`，不会自动使用框架的默认进程组。Mesh+Clos 仅在本 rank 检查配置和 JIT 准备结果，调用方须保证各 rank 的配置、设备映射和调用顺序一致，并负责处理单个 rank 失败。LL 此时返回容量缓冲区 `[C,H]`，即使设置 `do_cpu_sync=True` 也无法通过进程组取得精确接收行数。

### 可选的 Gloo/HCCL 进程组

框架已有 EP 进程组、需要借助它进行跨 rank 配置检查，或 LL 需要精确接收行数时，可以传入 `group=ep_group`。首页示例使用此方式。该组必须已初始化，后端为 Gloo 或 HCCL；由组内成员顺序确定 EP rank 和 world size，不能同时传入 `rank/world_size`。

| Mesh+Clos 使用位置 | 进程组的作用 |
| --- | --- |
| Buffer 初始化 | `all_gather` 检查 Dispatch 构建模式、工作区容量、超时、endpoint 和资源状态。JIT 版使用动态元数据 SHMEM 时也汇总预加载结果 |
| HT fresh dispatch（新建路由） | JIT 版每个 Runtime 首次使用 HT 时执行两次 `all_gather`，分别在 Notify 和发送数据前确认各 rank 已准备好。后续默认仅做本地检查 |
| HT cached dispatch（复用 handle） | 跳过 Notify。JIT 版每个 Runtime 首次使用 HT 时执行一次 `all_gather`，后续默认不再交换准备结果 |
| HT combine | 默认仅在本地检查参数，`debug_collectives=True` 时通过 `all_gather` 检查参数和错误状态 |
| LL dispatch，`do_cpu_sync=None/True` | `all_reduce` 汇总路由计数，返回精确的 `[R,H]` |
| LL dispatch，`do_cpu_sync=False` | 不通过该组汇总精确接收行数，仍返回容量缓冲区 `[C,H]` |

两种身份配置方式下，token payload 均由 SHMEM 和对应 kernel 传输。Gloo/HCCL 在此承担协调和计数，不替代 dispatch/combine 的数据通信后端。LL 系统测试默认使用 HCCL 进程组，测试控制组与 Buffer 是否接收该组的区别见[测试说明](../tests/README.md#ll-正确性与性能)。

默认构建预编译版（`DEEPEP_DISPATCH_JIT=OFF`），跳过 JIT 准备及其集体检查。JIT 版首次使用 HT 时，准备结果随表中的第一次检查交换。即使本机命中缓存，也要等其他 rank 通过检查后再保存程序句柄。
若同一逻辑 Mesh 跨主机且会话支持 LL，两种构建的首次 HT Dispatch 都会先用一次 `all_gather` 汇总 [QP0 路由检查](machine_backends.md)结果。
两种构建在跨机首次使用 LL 时都检查地址表准备结果。固定地址 SHMEM 的 JIT 版首次使用 LL 时还会汇总程序准备结果，跨机时两项共用一次 `all_gather`，与 `do_cpu_sync` 无关。

`ElasticBuffer(debug_collectives=True)` 需要传入进程组，且各 rank 设置一致。调试模式逐次核对 HT dispatch 参数，检查 HT combine、单独调用的 Notify，并在新建路由时同步通信流。
默认模式下，各 rank 必须按相同的顺序调用，并一致选择新建或复用路由。首次 HT 准备成功后，新建和复用路由均只做本地检查。若某个 rank 检查失败，调用方需要终止整个作业。

库不创建或销毁调用方的进程组，不初始化、重置或释放调用方的 NPU 设备。使用和销毁 Buffer 时保持创建时的设备与 ACL context。

### Global Clos 冗余专家内存与权重预取

Ascend 950 Global Clos V2 UDMA 支持专用 LB 对称区。主专家权重和梯度仍由 PyTorch 分配。冗余权重、量化系数和 FP32 梯度可作为同一块独立 SHMEM 分配的 Tensor 视图，不占用 Dispatch/Combine 工作区。构建 wheel 前，请确认 SHMEM SDK 支持 UDMA PUT 和 GET_REDUCE。

| 构造参数 `lb_allocation_plan_or_num_bytes` | 冗余张量 | 通信方式 |
| --- | --- | --- |
| 默认 `0` | 普通 NPU Tensor | 使用 EP 工作区分窗中转 |
| `ascend_deepep.BufferAllocator` | 计划中的 Tensor | 直接 PUT / GET_REDUCE |
| 32 字节对齐的正整数 | 从 `buffer.lb_storage()` 导出的视图 | 直接 PUT / GET_REDUCE |

所有 rank 使用相同的 EP 组、布局、分配次序、Tensor 字节偏移和算子调用顺序。构造时集体核对计划。启用 `lb_validate_layout=True` 还会逐次检查调用类型、核数、形状、数据类型、连续性和偏移，适用于联调，会引入主机集合通信。映射内容须由调用方保证一致。任一卡本地参数错误时停止整个作业，避免其他 rank 等待错误的集合操作。

```python
import torch
import ascend_deepep

# group、mapping、主专家张量及下方的计算函数由训练程序提供。
plan = ascend_deepep.BufferAllocator()
weights = plan.allocate((slots, hidden), torch.bfloat16)
scales = plan.allocate((slots, 8), torch.float32)
grads = plan.allocate((slots, hidden), torch.float32)
buffer = ascend_deepep.ElasticBuffer(
    group, num_bytes=ep_bytes, machine_type="global_clos",
    explicitly_destroy=True, lb_allocation_plan_or_num_bytes=plan,
)

buffer.lb_prefetch_weights(
    [weights, scales], [expert_weights, expert_scales], mapping,
).wait()
grads.zero_()
# 计算直接消费冗余权重，并将反向贡献写入 grads，主梯度预先写入本地贡献。
run_expert_forward_backward(weights, scales, grads)
buffer.lb_reduce_grads(grads, expert_grads, mapping).wait()

# 所有 rank 完成计算后，释放所有别名以及持有它们的事件和计算图。
del weights, scales, grads
buffer.destroy()
```

`allocate` 先返回 meta 占位，Buffer 构造后原对象绑定 NPU 地址。绑定前不要创建别名或修改占位。计划只能使用一次。手动指定字节数时可一次性导出一维 uint8 张量，再用 `storage.narrow(0, offset, nbytes).view(dtype).view(shape)` 分区。不要扩容、重绑或用会分配副本的转换替换视图。直接模式下，非空冗余张量必须属于当前 Buffer。主专家和冗余槽位必须避免读写重叠。

`lb_prefetch_weights(redundant_expert_weights, expert_weights, redundancy_mapping, num_sms=0, previous_event=None)` 接受单个 Tensor 或一一对应的非空序列。设每卡 L 个主专家、R 个冗余槽。每组源为 `[L, ...]`，目标为 `[R, ...]`，按行逐字节复制，支持独立的量化系数。每行大小相同且为 32 字节的正整数倍，首地址按 32 字节对齐。映射 `[rank, slot]` 指定目标槽对应的全局专家编号，`-1` 保留原值。远端请求按可用 QP 分流、按 64 MiB 切分并等待完成，同卡槽直接本地复制。

#### 生命周期与同步

- 两个算子均要求 `enable_fast_recovery=False`。专用 LB 区要求 `explicitly_destroy=True`，不支持图捕获和原位重建。需更换布局时先销毁，再创建新计划和 Buffer。
- 所有 rank 包括无有效槽的 rank 都需参与。每次提交可通过 `previous_event` 指定依赖，默认等待当前计算流。使用结果前在对应流调用 `wait()`。在额外消费流上读完 LB 区后调用 `buffer.record_lb_use()`，下一次 LB 操作将在通信流等待这些事件。跨层复用权重前先完成需要它的反向计算。梯度不会自动清零。
- 建议单一主机线程按全组一致顺序提交。EP 和 LB 复用通信流且遵守共享 Jetty 的串行要求，可与独立计算重叠。不可并发修改正在发送、接收或归约的存储。
- `wait()` 向当前流插入依赖。保留的 EventOverlap 仍可能持有 Tensor。显式销毁前停止提交，释放所有视图、切片、事件和框架保存的别名。任一卡仍有引用时，所有 rank 一起拒绝销毁，释放后可重试。销毁经过设备同步和全组屏障。异常 `abort_local()` 仅用于完成本机排空和远端隔离之后，不会发起集体释放。

### Global Clos 冗余专家梯度归约

Ascend 950 的 Global Clos V2 UDMA 后端提供 `ElasticBuffer.lb_reduce_grads`。当前要求 `enable_fast_recovery=False`。

```python
done = buffer.lb_reduce_grads(
    redundant_expert_grads, expert_grads, redundancy_mapping,
    num_sms=0, previous_event=None,
)
done.wait()
```

所有 rank 按同一顺序调用，使用相同的形状、映射和 `num_sms`。设 EP 组有 P 个 rank，每卡持有 L 个原始专家和 R 个冗余槽，H 是展平后的每行元素数。

| 参数 | 约束 |
| --- | --- |
| `redundant_expert_grads` | FP32 `[R, H]`，只读，允许 R 为零 |
| `expert_grads` | FP32 `[L, H]`，L 为正，保留原值并原位累加，不能与两个输入重叠 |
| `redundancy_mapping` | INT32 `[P, R]`，所有 rank 上内容相同，空槽填 `-1` |

当 `mapping[b, s] = g` 时，rank b 的第 s 行加到 rank `g // L` 的第 `g % L` 行。同卡和重复槽逐项累加。除 `-1` 外，编号必须在 `[0, P * L)` 内，越界会触发设备错误。主梯度使用普通 NPU 存储，冗余梯度按 Buffer 模式选择存储。起始地址及每行字节数按 32 字节对齐，H 为正且是 8 的倍数。三个张量必须在当前 NPU 上连续存储。

`num_sms` 按 AI Core 计，0 默认使用 1 个 AI Core（2 个 AIV）。通信流等待传入的 `EventHandle`，省略时等待当前流。读取结果或修改输入前，在使用方流上调用返回的 `EventOverlap.wait()`。再次调用会在已有结果上继续累加。

#### 实现与验证

专用 LB 模式从冗余梯度视图直接读取，默认模式先分窗将冗余梯度写入对称工作区。原始专家所在 rank 按槽位遍历，从下一个 rank 开始轮转，最后处理同卡槽。单个 AIV 在 QP0 上发起远端读归约，将远端梯度直接累加到本地 `expert_grads`。每次请求后调用 `aclshmemx_udma_quiet(peer)` 等待完成。同卡槽使用本地 FP32 原子加。所有 rank 完成读取后才能复用窗口。

[归约内核](../csrc/direct/kernels/lb/reduce_grads.cpp) 直接调用 SHMEM 的 `aclshmemx_udma_get_reduce_nbi<float, ACLSHMEMX_REDUCE_ADD>`。源地址使用本地对称窗口中的对应位置，由 SHMEM 映射到远端。目标地址是本地已有初值的梯度行。使用外部 SDK 时也需要该接口。

仅中转模式要求 EP 工作区在扣除控制区和 notify 数据后至少剩余 32 字节。单行可跨窗口，每个请求最多传输 256 MiB，长度参数按 FP32 元素数计。改变累加次序可能影响 FP32 末位。切换 SDK 后请重新构建 wheel。当前尚未完成 Ascend 950 实卡验证。

在源码目录执行主机调度测试。安装 wheel 并配置 Global Clos 环境后，至少用两卡验证。四卡用例还会检查三个远端向一个原始专家按序累加的结果。

```bash
python -m pytest -q tests/runtime/test_reduce_grads_host.py
torchrun --standalone --nproc-per-node=4 tests/clos/source/test_prefetch_weights.py
torchrun --standalone --nproc-per-node=4 tests/clos/source/test_reduce_grads.py
```

### 容量与运行时

#### Global Clos 多 Buffer

Global Clos / Mesh+PCIe 的 `Buffer` 与 `ElasticBuffer` 接受 `shmem_init_timeout_secs=600`（秒）。该参数统一设置 SHMEM 的 `shm_init_timeout`、`shm_create_timeout`、`control_operation_timeout`，覆盖 UID 和显式 IP/port 初始化及 bootstrap 控制操作。所有 EP rank 必须一致；仅接受 1～4294967 的整数，不接受 bool。它不改变 UDMA channel 建链轮询超时、设备算子超时或外部进程组/TCPStore 超时。

Global Clos / Mesh+PCIe 的 `Buffer` 与 `ElasticBuffer` 接受初始化参数 `combine_notify=False`。设为 `True` 时，UDMA combine 在通信 kernel 前执行独立 `cached_notify_combine_kernel`；原有完成同步仍保留。该参数在 Buffer 生命周期内固定，所有 EP rank 必须一致；benchmark 固定开启，普通调用默认关闭。它替代原 `DEEPEP_CLOS_PROFILE_COMBINE_NOTIFY` 环境变量。MTE 和需要独立 notify 的特殊阶段仍执行必要同步。

Global Clos / Mesh+PCIe 的 V2 `ElasticBuffer` 接受 `fused_layout_notify=False`。设为 `True` 时，fresh UDMA dispatch 将 layout 融入 notify；cached dispatch 和 combine 不变。该参数在 Buffer 生命周期内固定，同一 EP 所有 rank 必须一致；MTE 不支持开启。

同一进程可创建不同容量的 `Buffer` / `ElasticBuffer`，调用接口不变。每个对象持有独立的 SHMEM 实例、通信工作区、队列和同步状态。构造新对象不会销毁或扩展旧对象的存储：

```python
MiB = 1024 * 1024
cached_buffer = ascend_deepep.Buffer(
    ep_group, 64 * MiB, 0, machine_type="global_clos", explicitly_destroy=True,
)
buffer = ascend_deepep.Buffer(
    ep_group, 128 * MiB, 0, machine_type="global_clos", explicitly_destroy=True,
)
# cached_buffer 及其未消费的 handle 仍可继续执行 cached dispatch / combine。
# 各 rank 在对应通信完成后，按相同顺序释放各自的对象。
cached_buffer.destroy()
buffer.destroy()
```

上述容量仅为示例；实际容量仍按 shape 查询 size hint。同一时刻存活的对象须使用相同设备、EP 进程组与传输/QP 配置；各 rank 按相同顺序构造和销毁。默认 UID 初始化会为每个对象建立独立会话。显式 endpoint 须由调用方为每个存活实例分配独立端口。

V1 路由 handle 和 V2 `EPHandle` 都会保留所属 Buffer 的引用。handle 只能交回其原 Buffer，显式 `destroy()` 会使旧 handle 失效。Direct V1/V2 的 fresh 和 cached dispatch 输出拥有独立 GM 存储。通信完成后，只要保留输出 Tensor 的引用，复用或销毁原 Buffer 都不会覆盖输出。

V1 保留布尔参数 `zero_copy` 以兼容已有调用。省略、传 `True` 或传 `False` 都走同一实现。Global Clos UDMA 把 payload 直接写入接收方的输出 Tensor，Mesh+PCIe MTE 使用中转区。

Global Clos V2 的带权 cached dispatch 启用打包时，普通执行和图捕获都在 SHMEM 工作区尾部打包 TopK 索引和权重。`ElasticBuffer.get_buffer_size_hint()` 已计入打包区及对齐空间。若手动指定的容量不足，dispatch 会在启动 cached notify 前报错。

同一进程、同一设备上的 Direct V1/V2 Buffer 共用一条通信 stream，SHMEM 实例及存储仍各自独立。销毁一个 Buffer 不会销毁共享 stream。计算 stream 可以不同，输入就绪和输出完成仍通过事件衔接；异步调用允许通信与计算重叠，不表示两个 Buffer 的通信 kernel 同时执行。

所有 rank 须按相同顺序提交不同 Buffer 的操作，包括 dispatch、combine 和 barrier。建议由一个 Host 线程统一提交；本地线程锁或共享 stream 本身不能纠正跨 rank 不一致的调用顺序。创建和销毁也应统一组织，不与在途 Host 调用竞争。MPI bootstrap、MegaMoE 与 fused 实验入口保留独占运行时约束。

多 Buffer 用例使用两条计算 stream，由单 Host 线程按 old→new 顺序提交到共享通信 stream。覆盖容量共存、旧输出与 handle 保留、cached dispatch/combine，以及销毁后重建；每轮先提交两次 dispatch，再执行 CPU 精度检查。用例检查两个 Buffer 和重建实例复用同一通信 stream，核数保持每次 32 AIV。该共享 stream 版本须在目标设备重新回归，不将此前双通信流结果计为本版本通过。

```bash
python tests/clos/source/test_multi_buffer.py \
    --api v2 --ep-size 8 --num-tokens 129 --small-tokens 17 \
    --hidden 6144 --num-aiv 32 --cycles 20 --allocate-on-comm-stream
```

`--api v1` 验证 V1；V2 可加 `--expand` 覆盖专家展开与 unpermute/combine，`--dtype fp8` 覆盖量化 payload 和 scale。每项会逐 rank 输出 `MULTI_BUFFER_PASSED`，同时要求整个命令退出码为 0。`--trace-workers` 保存各阶段及计算/通信 stream ID；旧 `--serialize-streams` 参数保留兼容，当前始终按一致顺序提交。

多机 EP64 在 8 台节点上分别执行同一命令；`NODE_RANK` 取 0～7，
`MASTER_ADDR` 为 0 号节点的可达 IP，`MASTER_PORT` 为该作业独占的空闲端口。
每台启动 8 个进程，使用本机 device 0～7：

```bash
python tests/clos/source/test_multi_buffer.py \
    --api v2 --ep-size 64 --nnodes 8 --node-rank "$NODE_RANK" \
    --dist-init-method "tcp://$MASTER_ADDR:$MASTER_PORT" \
    --num-tokens 129 --small-tokens 17 --hidden 6144 --num-aiv 32 --cycles 5 \
    --allocate-on-comm-stream --expand
```

`Buffer/ElasticBuffer` 的普通 Runtime 接受 EP2/4/8/16/32/64/128/256/512。对称工作区至少 2 MiB，按 2 MiB 对齐，字节数不能超过 int64 上限；实际分配受设备内存和 SHMEM 地址空间限制。各 rank 的容量相同。**这是资源准入范围；算子的 EP、shape 和容量限制另见 Elastic 文档。**

`ElasticBuffer` 使用 MTE+URMA Session。`num_bytes` 可显式指定；省略时由 HT size hint 计算，不能据此满足 LL 的固定 8 GiB 要求。Mesh+Clos 的 `Buffer` 使用 MTE 配置，要求显式进程组、`num_nvl_bytes` 和 `explicitly_destroy=True`，拒绝非零 `num_rdma_bytes`；资源构造不启用 V1 通信算法。Global Clos / Mesh+PCIe 的 V1 通信能力见机型后端说明。

`ElasticBuffer(use_1g_huge_pages=True)` 默认为 SHMEM 工作区申请 1 GiB 大页；所有 rank 须使用相同设置。设置为 `False` 使用 SHMEM 常规分配。`num_bytes` 仍表示逻辑容量，实际分配包含页对齐和必要的保护区。

## 生命周期与失败处理

同一进程可持有配置兼容的多个 Session，不接管外部已初始化的 SHMEM。每个实例的参与 rank 必须遵守相同的通信顺序；构造和销毁由框架按一致顺序协调。通信失败后应结束并重启整个分布式作业。

Mesh+Clos 的两个 Buffer 类都要求 `explicitly_destroy=True`；Global Clos 也建议显式管理生命周期。使用结束后，所有 rank 显式调用 `buffer.destroy()`：先等待通信流完成，再执行 SHMEM 集体清理、释放工作区和关闭 Session。如使用进程组，在 Buffer 销毁后再销毁该组。成功销毁后重复调用不再释放资源，其他运行时操作拒绝使用已关闭的对象。

Mesh+Clos 忘记销毁时只发出警告并保留资源，不在 Python GC 或解释器退出时发起 collective。Global Clos 的异步在途资源同样不得依赖 GC 释放。局部参数错误或某个 rank 退出也不代表其他 rank 已安全退出，调用方须管理整个作业的超时与终止。

`EPHandle` 由成功的 dispatch 返回，与创建它的 Buffer 绑定。不要修改内部路由 Tensor，也不要跨实例传入 handle。HT 支持在约束内 cached dispatch 和重复 combine；LL 的可用操作见 [Elastic 接口](elastic.md)。输出 Tensor 拥有独立框架存储，但 Buffer 销毁后 handle 不能继续用于通信。

## 流与事件

`get_comm_stream()` 返回真实 NPU 通信流。`Buffer.capture()` 返回 `EventOverlap`，`ElasticBuffer.capture()` 返回 `EventHandle`，均记录当前流的事件。

`event.current_stream_wait()` 向当前流添加依赖，不等同于 CPU 等待设备完成。读取输出、复用输入或交给另一条流之前，调用方须建立对应依赖。输入的 dtype/contiguous 转换应在 capture 之前完成。

`EventOverlap` 保留事件及相关 Tensor；空包装只表示没有可等待的事件，不代表设备已完成执行。`register_hook_after_wait()` 注册的 hook 在添加等待后执行一次，不是设备执行完成回调。上下文管理器退出时仅对非空事件添加等待。指定 `release_handle=True` 后清除事件及内部资源，保留 `extra_tensors`；该空包装不能再次显式等待。

HT 的 `async_with_compute_stream=True` 不在返回前为计算流添加输出依赖，调用方通过返回事件连接后续计算。fresh Notify 仍回读计数。cached dispatch 支持 `do_cpu_sync=False` 并复用 handle 的计数。首次准备 HT、首次使用控制区或布局变化时仍可能有 Host 同步。

cached combine 复用 handle 的计数和布局，通过通信流上的 barrier 保护工作区，不保证所有调用均无 Host 阻塞。LL 只接受默认流选项。`ElasticBuffer.barrier()` 只支持显式 `with_cpu_sync=True, sequential=True` 的同步用法。

## 接口兼容范围

接口参考固定到 [DeepSeek DeepEP a56d6156](https://github.com/deepseek-ai/DeepEP/tree/a56d6156febcd9976e55adc85b5155bfac9f28f8)。[机器可读契约](../tests/api/api_contract.json)保存所选对象的参数、默认值、参考源码及哈希；它描述经过平台适配的接口，不代表上游全部 API 或行为均受支持。

这里保留 V1 Buffer 与旧版 V2 ElasticBuffer，不是升级为官方最新的 EPBuffer/V2.5。

容量和开关名称不承诺同名对象属性，也不代表对应通信路径已启用。V1 的 `num_qps_per_rank` 仅接受默认值 24；Elastic 构造接受 `num_allocated_qps=0/6`，HT 调用接受 `num_qps=0/2`，LL 调用只接受 0。QP 不作为所有 DMA 引擎的统一资源计数。

另有以下接口差异：

- `ElasticBuffer` 支持 `group=None` 配合 keyword-only 的 `rank/world_size`；传入有效进程组时由组取得身份。`get_buffer_size_hint()` 对应使用 `group=None, world_size=ep_size`，或传入进程组而省略 `world_size`。`None` 表示选择显式身份方式，不表示禁止传入进程组。
- `dispatch(do_expand=None)` 用于区分省略与显式传值。fresh 默认 expanded；cached 继承原 handle 的布局，显式冲突会报错。普通去重布局不在支持范围内。
- `EPHandle` 增加 `is_low_latency`，用于标识实际执行路径；combine 自动沿用该路径。
- 配置、拓扑及调优查询只在实际实现的范围内可用；保留签名的方法可能报 `NotImplementedError`。V1 通信和内置 autograd 不在本版本支持范围内。HT 的手动反向通信接线见 [Elastic 接口](elastic.md#前向与反向通信)；LL 暂不支持该流程。

API 契约和导入测试、资源/事件测试、设备通信测试分别运行，入口见[测试说明](../tests/README.md)。
