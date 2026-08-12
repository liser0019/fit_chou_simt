# ComputeLruResidentAddrs Parallel V1 优化记录

## 1. 基线与根因

production shape 为 `num_reqs/topk/capacity/max_token =
1/2048/4096/4096`。A5 已测得 ResidentAddrs submit+synchronize 延迟近似
随 miss 数严格线性：

| Miss | 基线延迟 |
|---:|---:|
| 0 | 0.016~0.017 ms |
| 512 | 0.484 ms |
| 1024 | 0.947~0.948 ms |
| 1536 | 1.410~1.411 ms |
| 2048 | 1.874~1.877 ms |

旧 kernel 使用 `req = blockIdx.x + threadIdx.x * gridDim.x`，Host 又令
`gridDim.x=num_reqs`。因此 `num_reqs=1` 时只有 thread 0 处理请求，其余
127 threads 立即退出。thread 0 还会先统计 valid 数，再次扫描相同 miss 发布
descriptor，导致 token、slot、block table 均重复访问。

## 2. 本轮优化

新增 opt-in backend `mixed_simt_parallel`，默认继续使用 `simt_serial`。
新 backend 只接管 `num_reqs=1, 0<topk<=2048`：

```text
1 mixed block
  -> asc_vf_call<ResidentAddrsParallelVf>(1024 lanes)
  -> lane t loads positions t and t+1024 once
  -> two 32-lane warp-prefix scans
  -> stable [all K][all V] direct-GM publication
```

每个 item 的 `slot / block_index / offset_in_block` 保存在 scalar register。
必须等两个 tile 的 prefix 都结束，才能得到最终 `total_valid` 和 V descriptor
起点，所以 item0/item1 均延迟到最后统一发布。没有 atomic rank，没有输入二次
扫描，也没有大数组 UB staging。

## 3. UB 与同步

dynamic UB 仅 288 bytes：

```text
warpTotals[32]  128 B
warpBases[32]   128 B
control[8]       32 B
```

每次 scan 由 warp 内五级 `asc_shfl_up`、warp 0 对 32 个 warp total 的
prefix，以及三个 `asc_syncthreads()` 组成。所有 1024 lanes（包括 inactive
lane）经过完全相同的 barrier 路径，VF 内不存在 early return。

## 4. 隔离与兼容

- public C/Python ABI 不变；
- LRU V3 不变；
- SparseCopy 和 registered Host DVA 路径不变；
- pure-SIMT serial symbol 继续位于 SIMT device library；
- mixed parallel symbol 独立位于 dav-c310 AIV/mixed device library；
- unsupported shape 显式记录一次 fallback 后调用 serial reference；
- 默认 backend 仍是 `simt_serial`。

## 5. 本地验证

### Pre-A5 hardening

在不修改 1024-lane/two-tile/warp-prefix 数学结构的前提下，V1.1 做了以下
源码级加固：

1. `offset_in_block` 的跨 scan metadata 从 `int64_t` 收窄为 `int32_t`，仅在
   最终地址计算时提升为 64 位；
2. token、slot、block id 和 block-table candidate 都限制在各 item 的 validation
   作用域内，缩短其静态 live range；
3. 不提前保存四个 64-bit 完整地址，仍只让紧凑 metadata 跨越两次 scan；
4. `blockBytesK/V` 从每次 item publication 计算调整为两次 publication 共用；
5. 显式包含 `simt_api/device_sync_functions.h`，不依赖传递 include 声明 barrier；
6. 新增 `actual_sha256`，它 hash 同步后的真实 device task count、完整 descriptor
   buffer 和 sentinel tail；原 `oracle_sha256` 继续只表示 CPU oracle；
7. 新增 `num_reqs=2` unsupported-shape 真机用例，逐元素验证 mixed selector
   fallback 到 serial 后的跨 row `[all K][all V]` 结果；
8. mixed ResidentAddrs 改由独立
   `MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS` capability 控制，不再借用 LRU 的
   `MF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN`。

这些修改只减少源码层面的 scalar 宽度、live range 和重复 uniform 算术；没有
Bisheng 寄存器分配报告前，不能声称 register 数量、spill 或 latency 已改善。
它们属于静态加固，不是新的 A5 性能结果。

已完成：

```text
CPU two-tile model vs serial oracle: PASS
boundary counts 0/1/31/32/33/.../2048 model: PASS
source-contract: PASS
Python syntax: PASS
shell syntax: PASS
NPU test discovery: tests skipped without A5 as expected
git diff --check: PASS
```

当前开发机没有 Bisheng/CANN/A5，因此以下仍为
`NEEDS_SERVER_CONFIRMATION`：

```text
dav-c310 mixed compilation
1024-lane launch
barrier/warp runtime correctness
serial/parallel device parity
registered Host three-op pipeline
performance
```

## 6. A5 验证顺序

1. build/install，检查两个 device library 的精确 symbols；
2. `mixed_simt_parallel` 分别运行 count=0/1/2048 smoke；
3. `simt_serial` boundary matrix；
4. 新进程运行 `mixed_simt_parallel` boundary matrix；两个进程除了各自逐元素
   对 CPU oracle 断言，还必须比较相同 `actual_sha256`；
5. `num_reqs=2` unsupported-shape fallback；
6. isolated 0/512/1024/1536/2048 miss、20-repeat A/B；
7. 前述稳定后再跑 isolated 1000-repeat A/B；
8. production 三算子两个方向 correctness 与 20 repeats；
9. 三算子 1000 repeats；
10. vLLM E2E regression。

如果出现 507034/507035、timeout 或 invalid GM，应停止压力测试并保存首个失败
日志；fallback 结果不得作为新 backend 性能。
