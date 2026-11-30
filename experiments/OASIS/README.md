# OASIS Twitter15 公开样例的 API 复现

论文 E0–E3 的历史实验可从 [统一实验入口](paper_e0_e3/README.md) 复跑。该目录提供各实验的输入、命令和结果说明。

本地入口 `run_api.py` 使用官方提交 `2ebf95cc615a9468d97c8dc8eef4ec97a0cec884` 所附的 `False_Business_0` 样例。程序在本机管理用户、信息流、关注关系和传播链，并调用项目现有的 OpenAI 兼容 API 选择行动。

从项目根目录运行以下命令。入口复用 `exp19_twitter15_deepseek.py` 的 API 客户端及项目已有依赖，默认从 `llm-collective-dynamics/.env` 读取 `LCD_API_BASE` 和 `LCD_API_KEY`。同名环境变量优先。默认模型为 `deepseek-v4.1-flash`，可用 `--model` 覆盖。

```powershell
python experiments/OASIS/run_api.py --steps 3
python experiments/OASIS/run_api.py --concurrency 8
```

第一条运行 3 轮，覆盖 9 分钟。第二条默认运行 30 轮，覆盖 90 分钟。可加 `--temperature 0.4` 设置推理温度，默认值为 0.2。按每轮 10% 激活率估算，30 轮约需 333 次模型决策。每批默认限制为 500 次逻辑请求，每次可能重试。用户激活与随机推荐使用独立随机数流。同一随机种子固定每轮参与决策的用户，API 输出仍可能在同一配置下变化。

## 实验设置

- 使用官方 CSV 的 111 个账号、85 条初始有向关注关系，以及账号 32 发布的根帖。真实曲线仅在模拟结束后读取。
- 每轮抽取活跃用户。每位活跃用户最多看到 2 条均匀随机推荐和 3 条按点赞数排序的关注来源帖子，重复展示合并。
- 模型返回一个字母，从当前信息流对应的菜单中选择不行动、点赞、关注或转发。每轮使用同一状态快照构建信息流，已验证的模型动作在构建提示后写入状态。转发保留具体父帖，同一账号在本案例至多产生一次转发。
- 规模包含根帖，深度从根帖的第 0 层起算，最大宽度取非根各层节点数的最大值。以整数分钟逐点对比模拟和官方曲线，取两者共同覆盖的第 0 至第 90 分钟（短测试取第 0 至第 9 分钟）。每项 NRMSE 使用该窗口内真实指标的峰值作分母。
- 与官方样例的差异包括 API 模型、动作提示词、固定 10% 活跃率、推荐排序、轮内可见性和评估窗口。官方旧入口依赖私有 Qwen-2 服务与未在 CSV 提供的逐小时活跃率。当前上游依赖 `unstructured==0.13.7` 在本机 Python 3.12 的 pip 安装中不可解析。这个入口独立运行上述模拟逻辑，使用官方数据和参考曲线。

输出在 `runs/<运行编号>/`。其中 `config.json` 记录参数，`actions.jsonl` 记录实际决策及 API 返回模型，`cascade.json` 保存每个传播节点的父帖和时间，`curves.csv` 保存模拟与真实曲线，`summary.json` 记录运行状态和指标。逐请求资料在 `requests/` 中。失败运行保留诊断材料，且带有 `failed` 状态。

2×2 对照固定温度 0.4、种子 42、30 轮、推荐和初始网络。所有配置都用 `--temperature 0.4 --concurrency 2 --max-requests 700`。基线无需附加参数。提示词组附加 `--prompt-policy active`。高活跃率组附加 `--early-activation 0.30 --early-minutes 30`。组合组同时附加两项。高活跃率在第 1–10 轮生效，其余轮恢复为 0.10。

分阶段策略试跑采用前 9 分钟 20% 激活率，之后恢复为 10%。积极提示词用到第 30 分钟，随后切回基线。

```powershell
python experiments/OASIS/run_api.py --temperature 0.4 --concurrency 8 --early-activation 0.20 --early-minutes 9 --prompt-policy active --active-prompt-minutes 30
```

## 新事件的固定网络迁移

`--transfer-event <源帖ID>` 从 OASIS 的 `all_topics.csv` 换入另一个 Twitter15 事件的源帖。源帖仍由代理 32 发出；代理资料和 85 条初始关注关系沿用公开样例，后续关注仍由各次模拟生成。运行不读取目标事件的用户资料；原始传播树仅用于评估。对每个真实用户取树中首次出现的时间，在 `0、3、6、…、90` 分钟分别累计，包含根帖作者。模拟侧也是累计去重人数，默认 111 人封顶。原始树的统计口径可能与 OASIS 的预处理曲线不同。

以下两条从项目根目录分别用已配好 API 的 Python 环境和有 Matplotlib、SciPy 的 Python 环境执行。运行入口默认读本地 `tmp/twitter-prefix-audit-20261123/dataset.zip`；单次运行可用 `--twitter15-archive` 指定同结构的原始压缩包。

```powershell
python experiments/OASIS/run_transfer.py
python experiments/OASIS/analyze_transfer.py experiments/OASIS/runs/<transfer-运行目录>
```

批量脚本选择三个未用于本策略校准的事件：蜘蛛照片（科技，90 分钟 90 人）、堪萨斯埃博拉检测报道（健康，109 人）、特斯拉内华达工厂（商业，133 人）。前两个在固定网络的容量内，第三个用于检查超出容量时的表现。每个事件各跑一次基线和冻结策略，使用同一温度 0.4、种子 42、90 分钟时长、推荐规则和初始网络；事件选择并非随机抽样。`plan.json` 保存配置，`runs.json` 索引各次运行，`comparison.json` 比较 3 分钟检查点上的平均绝对误差、早期误差及末端偏差。图中的点是实际检查点，平滑曲线只用于显示。此实验检验在固定人群中更换主题的效果，不能验证策略迁移到目标事件实际人群后的表现。

## 本地 Qwen 双卡提示词搜索

在已有 vLLM 环境中，将同一个 `qwen35-4b` 模型绑定到两个仅监听 `127.0.0.1` 的端口。`run_api.py` 按请求编号在两副本间轮询；它用受约束的动作字母输出和显式的请求种子。以下命令在推理服务器运行：

```bash
python experiments/OASIS/run_api.py --local-vllm-ports 18531 18532 --model qwen35-4b --temperature 0.4 --steps 3 --concurrency 16
```

搜索运行增加 `--cohort-size 600 --steps 30 --concurrency 24 --max-requests 2500 --early-activation 0.20 --early-minutes 9 --prompt-policy active --active-prompt-minutes 30 --transfer-event <Twitter15源帖ID>`。扩展社区保留 111 个公开案例代理，并用固定种子扩展 489 个合成代理及初始关注关系。候选另加 `--policy-file <JSON>`，其 `early`、`late` 字段分别替换 30 分钟及之前、30 分钟之后的共享指导语。所有本地策略使用相同的可见信息，包括当前轮时间及个人此前看到该事件的轮数。

复制每次运行的 `config.json`、`summary.json`、`curves.csv` 和 `diagnostics.json` 到搜索目录的 `run-<事件序号>-<策略>` 子目录（基线策略名 `manual`，候选从 `candidate-1` 起）。用已有外部模型 API 配置的机器运行 `python experiments/OASIS/prompt_search.py <搜索目录> --propose`：它仅发送两条基线的聚合统计并保存三个候选。全部候选运行完后执行 `python experiments/OASIS/prompt_search.py <搜索目录> --plot` 汇总三分钟 MAE 和对照曲线。搜索使用 Twitter15 的两条案例和一个种子，结果是训练集候选排序，不能用于汇报跨事件验证性能。

### 三个时点的曝光校准

保持共享提示词和社区不变，`--exposure-probabilities 早 中 晚` 为三个时段（到第 9、30、90 分钟）分别设置每个活跃代理看到该事件的概率。错过事件的代理本轮不需要调用模型，也不计入历史曝光。这个开关代表目标事件之外的注意力机会，未显式模拟其他帖子。阶段性的曝光概率是从训练曲线校准得到的模拟参数，不能当作 Twitter 的实测曝光率。

在两个本地 vLLM 副本就绪的服务器上运行 `python experiments/OASIS/fit_checkpoints.py fit-results --policy candidate-1.json`。脚本冻结较早时段的结果，再用两条训练事件在当前时点的平均平方误差挑选下一时段的概率，最后用同配置的始终曝光对照以及另一个种子复核。取回目录后用 `python experiments/OASIS/plot_checkpoint_fit.py fit-results` 绘制曲线。`trials.json` 保留每次试跑的误差和运行 ID，`fit-result.json` 保存最终序列和两个对照。两个事件都参与过拟合，换种子复核只检查随机性。

### 固定曝光下的个人提示词实验

使用上一轮共享曝光参数 `0.662 0.16 0.09`，固定 600 个代理、原有画像、初始关注关系、激活率和推荐逻辑。`--personal-prompt-bank` 为每个代理加载一份独立指导语，要求文件的代理编号完整且内容无重复。第一版将个人指导叠加在原提示词之后；第二版从第一版反馈中修订角色规则，并用新行为规则替代旧的分阶段指导语。两个版本都保留统一的动作菜单，Qwen 自己选择动作。创作偏好用于描述该代理重视的受众、内容、形式、语气和分享标准；实验没有开启原创发帖或改写转发文本。

`personal_prompt_optimizer.py` 调用已有大模型 API，根据聚合反馈改写五类代理的规则，再用固定的个人偏好渲染出 600 份独立提示。它不会上传公开案例用户画像、事件原文、测试集结果或逐人轨迹。`personal_prompt_trials.py` 在 vLLM 服务器上运行训练或留出组，`analyze_personal_prompts.py` 按 `evidence`、`select`、`report` 三步提取训练反馈、选定训练候选并比较冻结候选在留出事件上的结果。

校准惠普与 Big Bank Hank 两条 Twitter15 曲线时，可用 `calibrate_two_curve_prompts.py` 生成多轮候选。它读取共享提示词及 V3 的既有结果，将每个时段的曝光、动作数量和累计误差交给 API 提议新的共享提示及五类角色规则，再为同一批代理渲染 600 份个人提示词。候选策略中的阶段提示通过 `--policy` 载入，个人提示通过 `--personal-prompt-bank` 载入。两个复制进程仍由本地 Qwen 独立选择动作。

- `first` 生成第一轮候选；用 `personal_prompt_trials.py --case-set holdout --seeds 42 43` 分别模拟，并保存在对应候选的 `fit` 子目录。
- `refine`、`refine-again` 和 `refine-final` 分别用已完成的模拟结果生成下一轮；完成模拟后，`select` 用两事件平均 MAE 加上较差事件 MAE 的四分之一选择候选。
- 冻结选中的文件；用种子 44、45 重跑共享提示词、V3 和新候选，分别保存到 `baseline-fresh`、`v3-fresh`、`optimized-fresh`；`report` 验证配对运行的每轮曝光一致，并输出报告。两个事件已用于拟合，新的随机种子只检验同事件复跑的稳定性。



泛化测试用 `evaluate_frozen_twitter15.py`。`plan` 从 OASIS 已整理且有本地原始传播树的 Twitter15 事件中，排除已有实验事件，预先按十个题材及三档 90 分钟实际规模选 12 条，并记录策略文件哈希。`run` 按同一个清单和种子配对比较共享基线与冻结社区；`analyze` 核对每轮曝光并生成逐事件 CSV、复跑报告和传播曲线。真实规模仅用于分层选样和运行后评分；模型输入不包含目标传播树或拟合指标。

`refit_twitter15_community.py` 将上述 12 条事件转为训练集。`plan` 另选 12 个事件，过滤历史事件 ID 和可识别的同一新闻标题变体，并保持三档规模各 4 条；缺少同题材样本时，用同规模、较少出现的题材补位。`propose` 只读取训练事件的行为和曲线汇总，经两轮生成四个提示词候选。`select` 以训练种子 44 的全曲线 MAE 选出最佳候选，锁定提示词和测试清单的哈希；种子 45 用于训练事件复跑，46、47 用于新事件配对测试。`report` 检查提示词来源、参考树、每轮曝光一致性，并生成曲线和逐事件结果。
