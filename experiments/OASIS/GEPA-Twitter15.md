# Twitter15 同传播模式 GEPA 实验

本实验锁定 4B「早期活跃后衰减」的 5 个训练事件、2 个验证事件、3 个测试事件和 5 个备选。事件分组和原始传播树哈希见 `gepa_twitter15_manifest.json`。社区沿用 600 个 Qwen3.5-4B 代理及原曝光安排。外部 `gpt-6.2-sol` 读取结构化训练反馈，提出提示词修改。曲线分数由本地计算。

## 运行

在项目根目录执行。实测使用 GEPA 0.0.27。两个 vLLM 副本应能通过本机端口 `18541` 和 `18542` 访问。Windows 优先读取 `OASIS_GEPA_API_KEY`；也可读取当前用户在 `LOCALAPPDATA/OASIS-GEPA/gpt-ge.dpapi` 下的 Windows DPAPI 凭据。请勿把密钥写入工作区。

```powershell
python experiments/OASIS/gepa_twitter15.py check-api
python experiments/OASIS/gepa_twitter15.py smoke --output experiments/OASIS/runs/gepa-smoke
python experiments/OASIS/gepa_twitter15.py baseline --output experiments/OASIS/runs/gepa-baseline
python experiments/OASIS/gepa_twitter15.py search --output experiments/OASIS/runs/gepa-4b
python experiments/OASIS/gepa_twitter15.py test --output experiments/OASIS/runs/gepa-4b
```

`smoke` 在同一个训练事件上跑 9 分钟，最多用两次外部调用。`search` 在 90 分钟窗口内用训练种子 51、验证种子 52 和 53 生成 A–E 五组的提示词库。默认每个优化组给 GEPA 36 次样本评分预算，四组合用 48 次反思请求上限。可用 `--metric-calls` 和 `--reflection-calls` 修改预算。GEPA 评分计数包含缓存命中，每组实际完整仿真次数由归档目录记录。

- A 使用历史冻结库。B 搜索共享和角色提示的补充规则。
- C、D、E 从同一 B 版本和同一代理名单出发。名单基于 5 个训练事件里重复可观察的决策，默认最多 12 位代理，用 `--agents` 调整。各组继续输出完整的 600 条提示词。
- D 增加仿真日志中观察到的转发和可见帖关系。E 在同样的证据上检索本组先前接受或拒绝的修改记录。记录保存在该组的 `experience.json`。有限预算下只有被 GEPA 选中并保留的个人修改会进入最终提示词库。

先跑 `baseline` 时，A 组独立归档 5 条训练轨迹、4 条验证轨迹和 9 条测试轨迹。相同输出路径可在中断后重跑，已完成的轨迹在核对配置后复用。正式提示词搜索使用单独的输出目录。

`search` 写出 `locked.json` 后再执行 `test`。测试只在锁定的 3 个事件和 3 个新种子上运行。结果目录中的 `comparison.json` 包含逐事件和逐种子的曲线及误差，`gate.json` 按预定条件报告改善是否达标。备选事件未纳入本轮优化或验收。
