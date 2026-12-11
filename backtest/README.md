# RELIC 回测框架（M3）

这里是 M3 的回测部分：在时间点 T 把截至 T 的材料打包，交给一个隔离的预测器，然后和 T 之后真实发生的事对答案。现在用的是 stub KB，M1 的知识库做好以后，换成实现同样两个接口的 adapter 就能接上。

## 预测什么
切点 T = P 一轮消息的最后一条，而且发完之后 P 没再说话。问题是：如果 P 就停在这里，她回不回、多久回、回什么。
P 接下来怎么做由用户自己决定，不算她的行为，所以以“P 不再说话”为前提。

| 目标 | 谁来预测 | 怎么打分 |
|---|---|---|
| 回不回、多久回（6 档：≤2分 / 2-10分 / 10-60分 / 1-4时 / 4-24时 / 24h不回） | 统计模型，不用大模型 | 带删失的 log score、80% 区间覆盖率、2分/10分/1时/4时 的校准 |
| 回什么：反应档位 none/cold/deflect/alt/accept/warm（跟 dyad-strategy 用同一套） | 隔离子 agent | 命中率、和“总猜最常见”基线比、log loss |
| 回什么：示例原话 | 隔离子 agent | Sonnet 盲评相似度 0-3、chrF、长度误差、辨真率（判官能不能分出哪条是真的，越接近 50% 越像） |
| 讨好偏差 | 脚本算 | 预测的反应档期望值 − 真实值；预测热度 − 真实热度；预测 p(回) − 真实 |

## 时间模型（latency.py）
- 每条 P 的消息都是一个锚点。事件是她下一条消息，可以在任何平台。如果 P 在她回之前又说话了，这个锚点就算删失：知道她至少这么久没回，但不知道最后多久回。只有 P 连发直到她回复的那种算法，会把“不回”全吃掉（全量数据里 24h 不回只出现 13 次），所以必须按删失处理。
- 在 T 时刻，模型只用 T 当天之前就能知道结果的锚点，结果还没出来的按删失处理；她的作息窗只用 T 之前 45 天她自己的消息来拟合。
- 用加权 Kaplan-Meier 学“她清醒时间里的回复时长”，分热/温/冷三种情境，再层级收缩：冷 → 非热池 → 全体。最后用她的作息，把清醒时长从 T 往后换算成墙钟时间。
- 她刚说过话的话，30 分钟内不会被判成在睡觉，以观测为准。

## 内容预测（packer.py / prompts.py）
- 打包的内容：现在两边各自的当地时间、已知背景（KB 快照）、脚本算的互动数据、她的说话习惯和原话抽样、检索出的旧片段、最近 40 条聊天。
- 硬性检查（`assert_point_in_time`，任何一条不过就直接报错）：不能有 T 之后的消息；KB 的 known_at 和 valid_from 都要 ≤ T；没有聊天出处的用户口述不进包；标了 pending（待确认）的不进包；用户解读不进包；包里不能出现 RELIC、回测、用户希望之类的字样。
- 变体：`full` / `no_memory` / `no_style` / `no_relationship`（这三个是消融）/ `recent_only`（只给最近聊天）/ `control_generic`（对照组：只给 P 刚发的那几句，按普通人来推）。
- 预测器每次只看一个切点，不知道这个项目，提示词里明确告诉它不是来陪聊或替人许愿的。
- 切点按时间切成 tune 60% / holdout 40%，只报 holdout，调参只能看 tune。

## 用法
```
python -m backtest.run latency --db relic.db --config config --out OUT          # 全量时间回测，纯脚本
python -m backtest.run prepare --db relic.db --config config --out OUT --n 40   # 生成隔离提示词 + 答案（答案不给预测器看）
#  每个 prompts/*.txt 起一个 Sonnet 子 agent，把 JSON 结果存到 predictions/<同名>.json
python -m backtest.run judge-prepare --out OUT --batch 6                        # 盲评批次
#  每个 judge_prompts/*.txt 起一个 Sonnet 子 agent，结果存到 judge/<同名>.json
python -m backtest.run score --db relic.db --config config --out OUT            # 输出 score.json、per_item.json
```
依赖：M0 的 `scripts/`（放在 `m0scripts/` 下）、M0 生成的 SQLite、`config/`。测试命令：`python -m pytest tests`。

## KB 接口（M1 要实现的）
`snapshot(T) -> [Claim]`、`retrieve(T, query, k) -> [Mem]`，字段见 `backtest/kb.py`。Claim 必须带 known_at、valid_from/valid_to、source、provenance、status。

## 拟合循环（backtest/fit.py）
循环是这样的：在某个节点切断 → 把截至那一刻的材料打包 → 拿 P 当时真实发出的那句话去问预测器 → 把它的预测和她的真实回复对比 → 改「经验规则卡」→ 再来一轮。
- 改的只有规则卡，里面全是关于她的一般倾向。不改模型权重，也不针对某一条消息单独打补丁。
- 防过拟合的做法：
  - 按时间切成训练 60% / 验证 20% / 测试 20%。优化器（Opus）只看得到训练集。
  - 每轮从训练集里换一批新样本。
  - 每轮最多改 3 条，规则卡总共不超过 15 条，每条不超过 80 字。
  - 每条规则至少要有 3 个证据，而且来自 2 个不同的日子；不准抄某次回复里的稀有原话。
  - 改完要在验证集上配对 bootstrap，提升的概率 ≥ 80% 才采纳，否则回滚。
  - 每条规则带 learned_until，它之前的切点看不到这条规则。
  - 测试集只在最后跑一次，同时对比：最终规则卡 / 不带规则 / 对照组。
- 知识库默认整份进包（as_of 快照全部合格的断言，后期大约 340 条，约 1.6 万字）；`kb25` 变体只放 25 条，留作消融对照。
- 评分看的是含义，不看措辞：相似分、6 档反应、回不回、多久回。字面重合（chrF）只作次要参考。
- 后端：`--backend queue`（把提示词写进 queue/todo，结果放到 queue/done）、`fake`（离线测管线用）、`py:模块:函数`（以后接 sandbox 那边自带 key 直连的 Claude 或 DeepSeek）。
```
python -m backtest.fit init --db DB --config config --state S --claims /mnt/project-files/relic/m1/claims.jsonl --train-batch 20 --n-val 20 --n-test 20 --rounds 5
python -m backtest.fit step --db DB --config config --state S --backend queue   # 反复调用，直到 done
python -m backtest.fit status --state S
```

## 用 DeepSeek 跑
`--backend py:backtest.ds_backend:call`。key 从环境变量 `DEEPSEEK_API_KEY` 读，也可以用 `DEEPSEEK_KEY_FILE` 指向一个文件，**不要写进项目文件**。
预测和盲评用 deepseek-chat，优化器用 deepseek-reasoner，8 个并发。
云环境需要能访问 api.deepseek.com，已经建好的个人环境叫 "RELIC backtest (DeepSeek API)"。
