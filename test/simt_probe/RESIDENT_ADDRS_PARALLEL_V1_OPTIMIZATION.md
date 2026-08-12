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

已完成：

```text
CPU two-tile model vs serial oracle: PASS
boundary counts 0/1/31/32/33/.../2048 model: PASS
source-contract: PASS
Python syntax: PASS
shell syntax: PASS
NPU test discovery: 20 tests, skipped without A5 as expected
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
2. `simt_serial` boundary matrix；
3. 新进程运行 `mixed_simt_parallel` boundary matrix，并比较相同
   `oracle_sha256`；
4. production 三算子两个方向 correctness；
5. isolated 0/512/1024/1536/2048 miss、1000-repeat A/B；
6. 真实 K=1024B、V=128B 三算子 pipeline 1000-repeat。

如果出现 507034/507035、timeout 或 invalid GM，应停止压力测试并保存首个失败
日志；fallback 结果不得作为新 backend 性能。
