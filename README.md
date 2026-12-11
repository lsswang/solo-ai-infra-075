# 炼钢电炉过载诊断：动态溢出缩放 + 多步累积零漂移训练组件 & 电炉配电调度台

纯 CPU、单线程、PyTorch 实现。针对起弧瞬间电流幅值跨越数个数量级、
半精度（fp16）前反向 + 多步微批累积场景下的两类老事故：

* 窗口中途撞见 inf/nan，已攒下的半截梯度没清零便草草退回 —— 脏数据污染；
* 缩放倍数跌死在低位，微弱梯度在半精度里全数下溢归零 —— 参数纹丝不动，
  濒临折断的过载电极被放过（临界漏报）。

## 组件结构

```
furnace/
  scaler.py    动态溢出缩放器：溢出降倍、连胜升倍，不会跌死在低位
  trainer.py   HalfAccumTrainer：fp16 影子模型前反向 + fp32 主参数/主梯度缓冲，
               两路溢出检测方案（early 每批熔断 / master 步末统查），
               溢出整步作废零污染，降倍自动重算，解缩后可选范数裁剪
  baseline.py  FP32Baseline：fp32 整批单步高精度参考基线
  legacy.py    LegacyHalfTrainer：旧版缺陷写法（脏梯度 / 缩放跌死 / 溢出照更）
  model.py     过载诊断网（Tanh 有界激活：前向任何量级不溢出，重试必然收敛）
  data.py      合成电流波形、均等/参差微批切分、起弧烈峰注入
dispatch/
  registry.py  模型版本注册处：冻结快照禁止覆盖，按版本号拉取过载分值
  console.py   配电调度台：过载红线 / 电闸闭锁 / 需量配额 三路连环查验签发
  store.py     配电指令单据库：frozen 单据，凭单号查档，改单一律驳回
benchmark.py   性能基准：2048 条 × 8 微批 × 24 步（穿插起弧溢出与重算）
tests/         五组验收测试
```

## 关键设计

**零污染回退**：参数真值存于 fp32 主参数，优化器只作用于主参数；
只有确认全窗梯度有限之后才触碰主参数与优化器状态。任一微批冒出
inf/nan 即整步作废 —— 主梯度缓冲与影子梯度全部清空，主参数、
优化器内部状态与步前逐位一致（验收用 `torch.equal` 与状态序列化比对）。

**两路检测方案**（`mode='early' / 'master'`）：

| 方案 | 每批检查开销 | 溢出时后半段微批 | 适用 |
|---|---|---|---|
| master 步末统查 | ≈0 | 白算 | 平稳为主、溢出稀少 |
| early 每批熔断 | 每批一次扫描 | 起弧前段即止损 | 起弧频繁、批次靠后 |

基准实测（单核）：early 总计 ≈124 ms（检查 10.9 ms，少算 32 个微批），
master ≈113 ms（检查 1.7 ms）—— 均远低于 1400 ms / 360 MiB 预算。

**Tanh 有界激活**：前向激活逐层有界，起弧烈峰只会把反向梯度顶破
fp16 上限（降倍重算即可恢复），且反向梯度有界，缩放跌到 1 也必然算得完。

**旧版漏报复现**：`LegacyHalfTrainer` 保留三类历史缺陷 ——
脏梯度残留（`dirty`）、缩放恐慌压底只降不升（`panic_clamp`，倍数跌至
2^-24 后平稳窗梯度在半精度里全数归零）、溢出照更（`skip_on_overflow=False`，
参数灌成 NaN）。同一 24 步日程对照：新组件过载分 0.99 报警，旧版 0.46 漏报。

## 运行验收

```bash
python3 run_acceptance.py        # 正确性 + 性能 全量验收
python3 -m pytest tests/ -v      # 仅测试
python3 benchmark.py             # 仅性能基准（两路方案分项计时）
```

验收映射：

| 验收项 | 测试文件 |
|---|---|
| 整批/均等/参差切分紧贴 fp32 基线，多步不漂移 | `tests/test_accumulation_accuracy.py` |
| 溢出回退零污染、降倍重试成功、缩放回升 | `tests/test_overflow_rollback.py` |
| 旧版下溢/脏梯度/照更三类漏报事故复现 | `tests/test_legacy_miss.py` |
| 调度台五种工况裁定、老单禁止修改 | `tests/test_dispatch_console.py` |
| 1400 ms / 360 MiB / 分项算时 | `tests/test_performance.py` |
