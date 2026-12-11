# 隔离推演（本地版）

在你自己电脑上跑的一个小网页：选一个剧情里的时间点 T，以你的身份接着往下发消息，看“她”会不会回、多久回、大概回什么。

仓库里不带数据：先按 `data/README.md` 把你自己的 `relic_kb.db`、`claims.jsonl`、`config/` 放进 `data/`。不想装 Python 就用 exe 版（见根目录 README）。

## 它是什么，不是什么

- 它是**预测器**，不是陪聊娃娃。每次给的是概率和几条可能的原话，外加依据。
- “回不回、多久回”由**统计模型**算（只用 T 之前她的真实回复时间和作息），不靠大模型拍脑袋。
- “回什么”由**大模型**给，每次都是一次全新的独立调用：它只看到这一刻打包好的材料，不记得上一轮，不知道这个项目，不知道你希望什么。
- 本局你新发的消息、推出来的她的回复，只存在内存里。点“结束本局”或者关掉窗口，就全没了。

## 两种模式

- **画像模式（默认）**：模型先读一份“人物小传”，代入她，心里过一遍第一反应，再给预测。小传来自回测线程的拟合结果，回测里比普通预测器准（验证集相似分 1.25 对 1.16，命中率 53% 对 49%），但判官还是几乎总能认出哪条是模型编的，离“像她本人”还远。
  - 小传放在 `data/personas/`，每局只用写作资料截止时间 ≤ T 的最新一版，不会把 T 之后的事带进来。
  - T 早于所有小传的 built_until 时自动退回普通预测器，页面顶上会写明用的是哪个。
  - 回测线程以后按周重写小传，把新的 json 丢进 `data/personas/` 就会自动用上。
- **普通预测器**：不读小传，以旁观者身份推断。
- **原生对话**：把 T 之前最近 N 条聊天（40 / 200 / 1000 / 3000 可选）直接当成对话记录喂给模型：你是 user，她是 assistant，同一个人连发合并成一个回合，你隔了半小时以上的消息带时间戳。模型以为之前她那些话都是自己说的，接着往下回。小传和知识库作为一条只有它看得到的背景放进去。格式原样取自回测线程的 `backtest/native.py`。
  - 回测结论：读起来最像她（短、繁体普通话、会连发、不演），但意思猜中的程度没有赢打包格式，判官仍然 99% 认得出是模型写的。200 条是最好的长度，再往上加没有更好。
  - 它不会估“不回”的概率。回不回、多久回照旧看统计模型。每次预测抽 3 次，看它有多飘。
  - 可以勾选“让模型自己选动作”：回消息 / 只点个 ❤ / 晚点回 / 不回。这个选项回测没测过。
  - 用 Claude 时，背景说明放在你最后一条消息之后（Claude 的接口要求），DeepSeek 放在之前，跟回测一致。

## 模型能看到什么（隔离规则）

点网页里“看模型这一刻看到的全部材料”可以逐字检查。规则和回测完全一样，代码直接复用回测的打包器：

| 进包 | 不进包 |
|---|---|
| T 之前最近 40 条聊天，加上本局新发的 | T 之后的任何聊天 |
| 知识库**整库**：所有 verified、有聊天出处、置信 ≥ 0.5、known_at ≤ T 的断言 | 待确认（pending）的断言 |
| 她近 60 天的说话习惯统计和原话抽样 | 反讽风险中/高的断言 |
| 按当前话题检索出的旧聊天片段（只在 T 之前找） | 你的口述（默认不进；开局时可以勾选加入，会标明“没有聊天证据”） |
| 两边各自的当地时间（按 people.json 的时区和 tz_periods） | 任何写着项目名、回测、“用户希望”之类的字 |

时钟往前走（你等了几小时、她隔了多久回），知识库和统计模型也**不会**跟着往前看，永远钉死在 T。

## 第一次安装（Windows）

1. 装 Python 3.11 或更新版本（python.org 下载，安装时勾上 “Add Python to PATH”）。已经装了就跳过。
2. 把整个 `sandbox` 文件夹放到你电脑上任意位置，数据放进 `data/`。
3. 双击 `start.bat`。第一次会自动装依赖，然后弹出记事本让你填 `keys.env`。
4. 在 `keys.env` 里填 key（用哪个填哪个）：
   - Claude：`ANTHROPIC_API_KEY=...`，key 在 console.anthropic.com 的 API Keys 页面拿。也可以不填 key，改用 Anthropic 的命令行工具 `ant auth login` 在浏览器登录。
   - DeepSeek：`DEEPSEEK_API_KEY=...`，在 platform.deepseek.com 拿。
5. 保存，再双击 `start.bat`。浏览器会自动打开 `http://127.0.0.1:8765`。

key 只放在 `keys.env` 里，**别贴到任何聊天里**。这个网页只监听你本机，局域网里别人连不上。

Mac/Linux 用 `./start.sh`，其他一样。

## 怎么玩

1. 填一个截止时刻 T（她的香港时间，比如 `2026-09-01 22:30`），点“开一局”。会自动吸到 T 之前最近一个“你刚说完、在等她回”的时刻。
2. 在左下框里以你的身份发消息（一行一条），然后点“她会怎么反应？”。
3. 右边会给出：
   - 统计模型：24 小时内回的概率、中位时长、80% 区间、6 档分布
   - 大模型：反应档位分布（冷淡 / 回避 / 讨价还价 / 正常接话 / 热情）、3 条可能的原话和依据、它自己最没把握的地方
4. 往下走：
   - “按预测往下走”：按统计模型抽一个回复时间，再按概率抽一条原话当她的回复
   - “就当她回了这条”：指定用哪条
   - “假设她 24 小时没回”
   - “手动指定她的回复”：你想试别的走向时用
   - “时间快进”：模拟你憋着不发
5. 对答案：“看 T 之后真实发生了什么”只给你看，模型永远看不到。

右上角能切后端：DeepSeek（默认）/ Claude / 离线测试（不联网，只用来看界面）。

命令行参数（加在 `start.bat` 后面，或者 `python -m sandbox.server ...`）：
```
--backend claude              默认后端改成 Claude（不加就是 DeepSeek）
--claude-model claude-sonnet-5-5   换便宜点的 Claude（默认 claude-opus-5-5）
--effort low|medium|high      Claude 想多深（默认 medium）
--deepseek-model deepseek-flash    换 DeepSeek 的便宜模型（默认 deepseek-v4-pro）
--port 8765
```

费用大概：材料一次 1~1.5 万 token。Claude Opus 每点一次“她会怎么反应”大约 5~10 美分，Sonnet 一半左右，DeepSeek 便宜得多。

## Claude 还是 DeepSeek

别凭感觉，跑一样的回测点比一比：

```
python bt.py prepare --db data/relic_kb.db --config data/config --claims data/claims.jsonl --m1-scripts data/m1_scripts --out runs/base --n 40
python -m sandbox.bt_run fork --src runs/base --dst runs/claude
python -m sandbox.bt_run fork --src runs/base --dst runs/deepseek
python -m sandbox.bt_run predict --out runs/claude   --backend claude
python -m sandbox.bt_run predict --out runs/deepseek --backend deepseek
python bt.py judge-prepare --out runs/claude
python bt.py judge-prepare --out runs/deepseek
python -m sandbox.bt_run judge --out runs/claude
python -m sandbox.bt_run judge --out runs/deepseek
python bt.py score --db data/relic_kb.db --config data/config --out runs/claude
python bt.py score --db data/relic_kb.db --config data/config --out runs/deepseek
python -m sandbox.bt_run compare runs/claude runs/deepseek
```
（Windows 上 `python` 换成 `.venv\Scripts\python`。）

判官两边都用同一个（默认 Claude Sonnet），保证公平。看 `compare` 输出里 holdout 那几行：
- `tier_hit` 反应档位命中率，要比 `tier_baseline_hit`（总猜最常见那档）高才算有用
- `judge_sim` 原话像不像（0~3）
- `discrim_correct` 判官能不能分出哪条是真的，越接近 0.5 越像
- `bias_*` 讨好偏差，正数表示往好里猜

注意：DeepSeek 的服务器在国内。现在喂的是合成数据，无所谓；以后要是换成真实聊天，这一点你自己掂量。

## 文件
- `sandbox/engine.py` 一局的逻辑（截止、打包、时钟、时延模型、推进）
- `sandbox/backends.py` 后端（Claude 官方 SDK、OpenAI 兼容接口、离线假后端）
- `sandbox/server.py` + `sandbox/web/index.html` 本地网页
- `sandbox/bt_run.py` 回测换后端跑
- `vendor/backtest/` 回测框架原样拷贝（2026-12-03 版），打包规则以它为准
- `data/` 你的私有数据（不进仓库），`data/config.example/` 是配置模板
- `build_exe.bat` / `relic_sandbox.spec` / `launch.py` 打 Windows exe

## 已知局限
- 统计模型的“不回”样本很少（全量 24 小时不回只有十几次），所以它给的不回概率偏低，别太当真。
- 知识库里关系、感情类的断言大多还是待确认，按规则不进包，所以模型对“你们现在算什么关系”知道得不多。
- 大模型给的原话口吻靠她的原话抽样学，抽样每局固定，换个 T 会变。
