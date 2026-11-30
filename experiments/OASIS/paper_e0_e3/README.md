# OASIS 论文实验工程 E0–E3

统一入口是 `run.py`。从仓库根目录运行下面的命令。入口调用 `experiments/OASIS/` 里的历史实现，保留了原脚本的参数和结果格式。工程依赖当前仓库的 OASIS 源码、公开数据和历史归档。

```powershell
$entry = "experiments/OASIS/paper_e0_e3/run.py"
$out = "experiments/OASIS/runs/paper-e0-e3-reproduction"
python $entry --help
python -m pip install -r experiments/OASIS/paper_e0_e3/requirements.txt
```

推荐 Python 3.12。GEPA 和历史拓扑绘图安装 `requirements-optional.txt`。E2 和 E3 的正式仿真还需要已启动的本地 Qwen3.5-4B vLLM 服务。使用新的输出路径复跑。GEPA 的 `search` 和 `test` 使用同一个输出目录，产物锁定后再运行测试。

### 准备输入

- 将 Twitter15/16 原始归档和 Twitter15 源帖索引放到仓库根目录下的 `tmp/twitter-prefix-audit-20261123/dataset.zip` 和 `tmp/twitter-prefix-audit-20261123/Twitter15.txt`。源帖索引采用 `user_id<TAB>tweet_id<TAB>text<TAB>label`。
- OASIS LLM 运行还需要公开上游样例。将 `camel-ai/oasis` 克隆到 `experiments/OASIS/upstream`，检出提交 `2ebf95cc615a9468d97c8dc8eef4ec97a0cec884`。如数据由 Git LFS 管理，按上游说明获取。历史公开样例使用 `data/twitter_dataset/`。
- `config/` 提供已冻结的 600 人初始图、双事件曝光校准策略和 GEPA 初始提示库。20 事件冻结对照、归档论文表和 GEPA 续训仍需按对应章节准备原历史输入。历史结果目录均在 `experiments/OASIS/runs/`，文中的归档链接在恢复相应目录后可用。

## E0 · 概率基线与论文表

- **回顾拟合**从 Twitter15 传播树提取第 0、3、…、90 分钟的累计独立参与人数。每个事件用真实全程曲线拟合三个增长概率。原模型的分段点为 9、30、90 分钟，仿真容量为 600 人。
- **预测基线**沿用历史上 988 条校准事件和另外 20 条评价事件的冻结清单。本命令只计算概率模型，使用校准事件估计共享参数，也保留对 20 条完整曲线逐事件拟合的参考值。
- **论文表**从已有概率及 LLM 运行归档抽取结果。脚本按事件 ID 和完整真实曲线逐一核对，先对每个事件的多个随机种子平均模拟曲线，再计算全程及 3、21、90 分钟的误差。它从历史归档读取结果，独立于前两条命令的新输出。

```powershell
python $entry e0-prepare "$out/e0/manifest.json"
python $entry e0-fit "$out/e0/manifest.json" "$out/e0/full-curve" --workers 4
python $entry e0-predict "$out/e0/predictive-20"
python $entry e0-report "$out/e0/paper-table"
```

默认输入是 `tmp/twitter-prefix-audit-20261123/dataset.zip` 和同目录的 `Twitter15.txt`。可用 `e0-prepare --archive ... --texts ...` 指定其他位置。20 事件预测读取 `runs/digg2009-prompt-comparison-plan-20261129/inputs/` 的冻结输入并校验哈希。主要输出是 `curves.json`、`best-configs.csv`、`probability.json`，以及论文表的 `summary.csv` 和 `per-event.csv`。

源码包括 [fit_twitter15_probability.py](../fit_twitter15_probability.py)、[digg_comparison/run.py](../digg_comparison/run.py) 和 [extract_paper_baselines.py](../extract_paper_baselines.py)。历史论文表是 [summary.csv](../runs/paper-baselines-20261130/summary.csv)。其中 12 事件主表的回顾拟合参考 MAE 为 4.60 人。20 事件预测基线是独立的实验组。

## E1 · 四种初始拓扑

统一比较随机、单层小社区、嵌套社区、扩展 OASIS。历史 E1 运行使用 **600 个节点、447 条关注边**，匹配各账号的关注数量。源帖发布者的直接关注者数量随图而异。程序筛选第 90 分钟累计参与人数严格小于 500 的 Twitter15 级联，对所有图用同一批事件拟合和回评。仿真内部以一分钟更新概率传播，适合复跑历史概率对照。论文的三分钟一轮 LLM 仿真由 E2/E3 的 OASIS 入口运行。

```powershell
python $entry e1-fit --output "$out/e1/four-topologies" --fit-draws 4 --eval-draws 24
```

默认使用历史 600 人 OASIS 初始图。可用 `--oasis`、`--archive`、`--texts` 覆盖输入。主要输出为 `summary.json`、`graphs.json`、`population-curves.json` 和 `per-event.csv`。历史归档纳入 1,361 条，同样本全程 MAE 为随机 15.51、单层 16.70、嵌套 15.50、OASIS 22.23 人。

另有两个历史入口。前者使用按时间划分的概率模型，包含纯分支基线。后者读取已完成的 Digg/OASIS LLM 轨迹并生成配对报告。

```powershell
python $entry e1-equivalent --output "$out/e1/chronological" --draws 768 --forecast-draws 192

$runs = "experiments/OASIS/runs"
$digg = "$runs/digg2009-prompt-comparison-plan-20261129"
$oasis = "$runs/oasis-expanded-topology-comparison-20261129"
python $entry e1-compare-digg "$digg/results" "$oasis/results" "$digg/inputs/digg-network-600.json" "$out/e1/digg-report" --font "$env:WINDIR/Fonts/msyh.ttc"
```

如果系统没有微软雅黑，将 `--font` 指向系统中的其他中文字体文件。如需重新执行 20 事件的 LLM 对照，可用 `e1-replay-digg OUTPUT --topology digg2009` 和 `e1-replay-digg OUTPUT --topology oasis-expanded`。两组各用一个输出目录。该入口沿用冻结输入、vLLM、Git 提交记录和历史推理检查，可通过子命令的 `--help` 查看端口和并行参数。

源码包括 [compare_twitter15_graph_fits.py](../compare_twitter15_graph_fits.py)、[fit_twitter15_equivalent.py](../fit_twitter15_equivalent.py) 和 [compare_topologies.py](../digg_comparison/compare_topologies.py)。历史四拓扑结果是 [summary.json](../runs/twitter15-four-topologies-under500-20261130/summary.json)。

## E2 · 活跃与曝光机制

历史的双事件校准固定 600 人社区、原候选提示和信息流组装规则，逐段搜索曝光门控。校准点是 9、30、90 分钟，活跃率在前 9 分钟为 20%，随后为 10%。共享拟合结果是 `0.662 0.16 0.09`。逐事件入口分别搜索各自的曝光参数。默认使用历史候选文件 `runs/prompt-search-20261128-2RRNDCMF/candidate-1.json`，可以用 `--policy` 覆盖。

```powershell
New-Item -ItemType Directory -Force "$out/e2" | Out-Null
python $entry e2-fit "$out/e2/shared" --ports 18531 18532
python $entry e2-per-event "$out/e2/per-event" --ports 18531 18532
```

单事件重放入口可固定同一事件、提示词和种子，分别改变活跃率或曝光概率。例如：

```powershell
python $entry e2-replay --transfer-event 536962520477470720 --output-dir "$out/e2/replay" --activation 0.10 --early-activation 0.20 --early-minutes 9 --exposure-probabilities 0.662 0.16 0.09 --seed 42
```

此命令演示独立的单事件配置。可传入 `--initial-follow-network`、`--policy-file`、`--personal-prompt-bank` 复用指定图和提示。信息流候选来源与排序沿用 `run_api.py` 中的规则。历史归档支持复跑活跃率和门控对照，固定曝光预算下改变推荐排序的论文消融目前待实现。

源码包括 [fit_checkpoints.py](../fit_checkpoints.py)、[fit_each_event.py](../fit_each_event.py) 和 [run_api.py](../run_api.py)。历史输出为 [共享拟合](../runs/checkpoint-7AdugON7/fit-results/fit-result.json) 与 [逐事件拟合](../runs/checkpoint-7AdugON7/per-event-results/event-fit-result.json)。

## E3 · GEPA 提示词优化

正式实验沿用 600 人 OASIS 环境、冻结初始提示词和曝光安排。历史事件清单包含 5 训、2 验、3 测及 5 个备选。A 使用历史冻结提示库，B 优化共享和角色规则。C、D、E 从同一 B 版本出发，比较个人提示优化及不同反馈。GEPA 只在开发阶段搜索，测试入口从锁定产物读取提示词。

```powershell
python $entry e3-gepa manifest --output "$out/e3/event-manifest.json"
python $entry e3-gepa baseline --output "$out/e3/baseline" --ports 18541 18542
python $entry e3-gepa search --output "$out/e3/formal" --baseline-run "$out/e3/baseline" --ports 18541 18542
python $entry e3-gepa test --output "$out/e3/formal" --baseline-run "$out/e3/baseline" --ports 18541 18542
```

`manifest` 可离线运行。`baseline`、`test` 需要本地 vLLM。`search`、`smoke` 和扩展实验还使用外部反思 API，读取 `OASIS_GEPA_API_KEY` 或历史 Windows 凭据。`e3-gepa check-api` 会发送一个测试请求。原版使用 `runs/refit-twitter15-7bFpbkdO/wave-2/2/` 中已冻结的初始提示词和策略。

```powershell
python $entry e3-extend "$out/e3/extension"
```

续训入口默认读取历史正式 GEPA 锁定目录 `runs/gepa-twitter15-formal-20261129/`、端口 18541/18542 和仓库的 Twitter15 归档。如需接上本次新运行，传入 `--prior-run "$out/e3/formal"`。使用四个实例时可传入 `--ports 18541 18542 18543 18544`。主要输出包括 `locked.json`、`test/comparison.json`、`test/gate.json` 和扩展实验的 `comparison.json`。详见 [GEPA 说明](../GEPA-Twitter15.md)、[正式测试结果](../runs/gepa-twitter15-formal-20261129/test/comparison.json) 和 [扩展测试结果](../runs/gepa-twitter15-extension-20261130/comparison.json)。

## 实验之间的关系

E0 提供同事件的概率参考。E1 和 E2 分别复跑拓扑与活跃、曝光条件的历史对照。E3 复跑在历史环境里优化和评估提示词的流程。历史实验各有自己的训练事件、时间粒度和冻结配置，应按上面的输入清单复现。新的三因素交叉实验和 Twitter16 外部验证分别属于后续 E4、E5。
