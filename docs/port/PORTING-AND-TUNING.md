# Radiance 2.6.0 on RX 7900 XTX (gfx1100 / RDNA3) — Qwen4-35B-A3B 移植与调优日志

## 结论
Qwen4-35B-A3B IQ4R-V4 首次在 RDNA3（gfx1100）上跑通，上游只提供 RDNA4 目录
（docs/QWEN4-35B.md：The RDNA4 kernel catalogue provides this combination）。

## 补齐的算子/单元（14 个文件，见 radiance-r3d-port-*.tar.gz）
1. libr3d/r3dh_hc.hip              手写 hc_enter / hc_write / qsa_score
2. libr3d/r3d_hc_read.hip          从 libhalo 移植（2053 行）
3. libr3d/r3d_mtp_enter.hip        从 libhalo 移植（592 行）
4. libr3d/r3dh_hc_fp8.h/.f16/.lm.h 移植的头
5. libr3d/r3d_fp8_layout.cpp       joined-E4M3 权重布局钩子（含命名空间垫片）
6. libr3d/r3d_attn_bs4_decode.hip  4-token KV 页的 decode 单元
7. libr3d/r3d_attn_bs4_prefill.hip 4-token KV 页的 prefill 单元
8. libr3d/r3d_attn_decode_h256.hip A_BLOCK_SIZE 可覆盖
9. libr3d/r3d_rows.cpp             新增 9 条 row（hc_* / qsa / bs4 attention / mtp）
10. libr3d/r3dh_common.h           r3dh_ldg 辅助
11. libr3d/CMakeLists.txt          新增编译单元

## 踩坑
- 函数指针 vs 函数原型：`extern "C" R3dLayoutFn x;` 使 row 表存的是垃圾指针 → SIGSEGV in weight_refusal
- 声明期 plane 只有几何没有数据：布局钩子的守卫不能要求 data 非空
- 诊断利器：debug-graph: true（YAML 键，非命令行）打印每个 band 的逐行拒绝原因

## 最终配置（models/qwen4-radiance-final.yaml）
max-model-len 327680, kv-cache-dtype i8, kv-host-tokens 344064, kv-resident 65536,
ngram-placement disk, num-speculative-tokens 2, max-num-seqs 2

## 实测（服务端日志口径）
| 上下文 | 预填 | 解码 |
|---|---|---|
| 4.2K | 6600 | 179-182 |
| 12.6K | 6500 | 187-190 |
| 52.5K | 5000 | 169-171 |
| 69.5K | 4600 | 159.6 |
| 301-308K | 1850 | 123.8 |

## 调优记录
- num-speculative-tokens: 0→126, 1→163, 2→164-192, 3→163, 4→143 （2 最优）
- kv-resident: 8192→144.5/115.9, 32768→156.6/118.4, 65536→159.6/123.8, 131072→159.1/121.7 （65536 最优）
- 早期"投机负收益"结论错误：流式客户端把 SSE delta 当 token 计数（投机时一个 delta 携带多 token）

## 全量调优实测（每项 4K/52K/300K，spec=2，ring 65536，PLE 落盘）

| 变体 | 4K | 52K | 300K | VRAM | RAM可用 |
|---|---:|---:|---:|---:|---:|
| baseline: 4K=174.7tok/s(ttft 0.61s)&nbsp;| 52K=157.5tok/s(ttft 11.26s)&nbsp;| 300K=118.0tok/s(ttft 167.37s)&nbsp;| VRAM 20959MiB RAMavail 22824M
| kv-nseqs-1: 4K=178.5tok/s(ttft 0.60s)&nbsp;| 52K=161.8tok/s(ttft 11.27s)&nbsp;| 300K=119.3tok/s(ttft 166.99s)&nbsp;| VRAM 20818MiB RAMavail 23750M
| kv-host-655360: 4K=175.3tok/s(ttft 0.60s)&nbsp;| 52K=146.7tok/s(ttft 11.27s)&nbsp;| 300K=131.3tok/s(ttft 166.89s)&nbsp;| VRAM 21177MiB RAMavail 19440M
| ring-98304: 4K=167.0tok/s(ttft 0.60s)&nbsp;| 52K=156.0tok/s(ttft 11.28s)&nbsp;| 300K=126.9tok/s(ttft 167.05s)&nbsp;| VRAM 21312MiB RAMavail 22847M
| ngram-ram: 4K=178.1tok/s(ttft 0.53s)&nbsp;| 52K=158.7tok/s(ttft 11.26s)&nbsp;| 300K=89.8tok/s(ttft 167.11s)&nbsp;| VRAM 20989MiB RAMavail 3012M
| batch-4096: 4K=182.5tok/s(ttft 0.61s)&nbsp;| 52K=157.1tok/s(ttft 11.26s)&nbsp;| 300K=125.2tok/s(ttft 166.89s)&nbsp;| VRAM 20950MiB RAMavail 22575M
| headroom-1024: 4K=186.9tok/s(ttft 0.59s)&nbsp;| 52K=144.0tok/s(ttft 11.26s)&nbsp;| 300K=125.7tok/s(ttft 166.91s)&nbsp;| VRAM 20952MiB RAMavail 22588M
| placement-tiered: 4K=171.1tok/s(ttft 0.60s)&nbsp;| 52K=154.5tok/s(ttft 11.27s)&nbsp;| 300K=118.6tok/s(ttft 167.07s)&nbsp;| VRAM 20952MiB RAMavail 22597M
| combo-655360-b4096: 4K=191.7tok/s(ttft 0.60s)&nbsp;| 52K=168.9tok/s(ttft 11.26s)&nbsp;| 300K=117.0tok/s(ttft 167.01s)&nbsp;| VRAM 20955MiB RAMavail 22625M
| combo-491520-b4096: 4K=167.5tok/s(ttft 0.60s)&nbsp;| 52K=156.9tok/s(ttft 11.28s)&nbsp;| 300K=119.5tok/s(ttft 167.07s)&nbsp;| VRAM 20951MiB RAMavail 22645M
| combo-655360-b4096-n1: 4K=170.9tok/s(ttft 0.60s)&nbsp;| 52K=151.1tok/s(ttft 11.27s)&nbsp;| 300K=119.3tok/s(ttft 167.03s)&nbsp;| VRAM 20816MiB RAMavail 23566M

## 结论
- num-speculative-tokens=2 最优（0:126, 1:163, 2:164-193, 3:163, 4:143）
- kv-resident=65536 最优（8192:144/116, 32768:157/118, 65536:160/124, 131072:159/122）
- ngram-placement=disk 必须（ram 时 300K 掉到 89.8，内存仅剩 3 GB）
- max-num-seqs=1 与 2 差异在噪声内；gpu-headroom 512/1024 同理
- 其余单项（kv-host-tokens / batch / placement）差异 5-10%，与运行间噪声同量级

## 调优清单最终结论（10 项）
| # | 项 | 结果 | 定稿 |
|---|---|---|---|
| 1 | num-speculative-tokens | 0→126, 1→163, 2→164-193, 3→163, 4→143 | 2 |
| 2 | kv-resident | 8192→144/116, 32768→157/118, 65536→160/124, 131072→159/122 | 65536 |
| 3 | kv-cache-dtype | fp8 被插件拒绝（不支持 E4M3 缓存）；i6r 66 band 无内核 | i8 |
| 4 | max-num-seqs | 1 vs 2 差异在噪声内 | 2 |
| 5 | kv-host-tokens | 655360 帮 300K(+11%) 伤 52K(-7%) | 344064 |
| 6 | ngram-placement | disk 118 vs ram 89.8 @300K（内存剩 3GB） | disk |
| 7 | max-num-batched-tokens | 4096 略好但噪声内 | 默认 |
| 8 | gpu-headroom-mib | 波动 | 512 |
| 9 | placement | expert_tiered 无收益 | 默认 |
| 10 | prefix-cache-mib | 流式组自动关闭 | 1024 |

测量噪声：单次运行 ±10~12%（同一基线两次为 118.0 与 130.9），5~10% 的差异不作为收益。

## 最终验证（定稿配置，服务端日志口径）
| 上下文 | 预填 tok/s | 解码 tok/s |
|---|---|---|
| 4.2K | 6600 | 193.4 |
| 12.6K | 6500 | 186.4 |
| 52.5K | 5000 | 151.5 |
| 301K | 1885 | 130.9 |
显存 20.02 GiB（20870 MiB used），内存 9.1 GB。

## 三项"剩余机会"的实测结论（全部否决）
1. q_len=3 专核 / M=3 GEMM：**已是最优**。spec=2 每步 8.7 ms 产出 1.68 token vs spec=0 每步 8.13 ms 产出 1 token
   → M=3 只贵 7%（RDNA4 官方为 1.6 倍）。逐算子：logits_gemm 1.05x、attn_paged 1.02x、
   moe_gemm_q 1.83x（绝对量仅 +23 µs/次）、gemm_nt_q 1.11x。
   draft pass 新增 embed_lookup_q 471 µs（n_vocab=160M 的 2-bit 头）+ gemm_nt_q w2a8 231 µs + mtp_enter 38 µs ≈ 7%。
2. draft 接受率：spec=2 为 68%，spec=3 无增益（163 vs 164 tok/s）→ 接受率在第 2 位置饱和。
   draft 头是容器固化的 2-bit（rad-info: mtp.draft_head.weight codes=u2），无法在不换容器的情况下提升。
3. 长上下文预填：三个杠杆全部无效（301K 提示）：
   - 默认:            TTFT 159.61 s (1888 tok/s), 解码 136.5
   - batched-tokens 8192: TTFT 159.50 s (1890), 解码 135.5
   - ngram=ram:       TTFT 159.91 s (1884), 解码 121.3（内存压力）
   - ring 8192/32768/65536/131072: TTFT 均 ~167 s
   → 预填瓶颈是 host-authoritative KV 的分块 staging 本身，非 ring/分块/PLE。

## 预填退化的根因（选项 C 的调查结果）
用 RADIANCE_KV_STAGE_TRACE + --profile-ops 在 52K / 300K 两档实测：

### stage 不是瓶颈
- 52K 预填: 56 次 stage, 8.8 GiB 搬运算 (占 11.3 s 的约 3%)
- 300K 预填: 302 次 stage, 248 GiB 搬运 (按 26 GB/s 约 10 s, 占 150 s 的 7%)

### 真正的瓶颈: qsa_score（我移植时手写的内核）
300K 预填的逐算子表: total 164.4 s 中 qsa_score 11 个站点合计 119 s = 72%
- 每次调用 79.4 ms, 而它只需读 21 MB 的分页块表
- 根因: grid=(nb/16, M) → 每个查询行独立重读整张 bkey 表 → 128× 冗余

### v2 优化（已上线，输出与 v1 逐 token 一致）
- 每线程一个 block, uint4 读 8 个 bf16, 去掉 wave 归约
- 内核 79.4 → 47.8 µs/次 (1.66×), 300K 预填 167 → 150 s (+9%)
- 仍然低效的原因: 每个 (query, block) 对都重读 1 KB 的 q → 10.7 GB/次

### v3 方案（下一步）
共享内存分块: 工作组 = 32 查询 × 64 block, k tile 16 KB + q tile 32 KB
→ 全局流量 246 MB/次 (vs 13 GB), 预计 1-2 ms/次
→ 300K 预填预计 150 s → 约 50 s (6 200 tok/s), 为 Strata 的 1.65 倍

### 增长规律
Radiance 预填 ∝ 上下文²（每个 chunk 对全历史打 indexer 分）; Strata 预填近似线性
→ 这就是 52K 时 Radiance 更快 (5 026 vs 3 946)、300K 时被反超的原因

## v3: qsa_score 的 WMMA 重写（已完成，收益巨大）
问题: v1 每次 79.4 ms, 因为 grid=(nb/16, M) 让每个查询行重读整张块表 (128x 冗余),
      每个 block 只有 16 次 MAC 却要 20 次 shuffle。
做法:
  - 一个 wave 拥有 16 查询 x 16 block 的瓦片, q 和 k 暂存到共享内存各一次
  - 每个 head 是 16x16x16 bf16 wave MMA (halo::mma), 最后在寄存器里 sum_h relu(acc_h)/sqrt(n)
  - 行序列不一致时 (批内跨请求) 走标量回退路径
  - M < 16 (解码) 时仍走 v2 的每线程一 block 形式, 避免 16 行瓦片算 15 行空转
实测:
  - qsa_score 每次: 79.4 ms (v1) -> 47.8 ms (v2) -> 4.96 ms (v3)  = 16x
  - 300K 预填: 167 s (v1) -> 150 s (v2) -> 68 s (v3) = 2.35x
  - 300K 预填速率: 1888 -> 2059 -> 4429 tok/s  (Strata int8 为 3764, 我们快 18%)
  - 输出与 v2/v1 逐 token 一致
  - 短中上下文解码不变 (179-181 / 168.6)
