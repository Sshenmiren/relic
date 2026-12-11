# data/ —— 你的私有数据放这里（仓库里故意是空的）

沙盒启动时要这些文件，全部由 RELIC 流水线生成，**不要提交进 git**（根目录 .gitignore 已经挡住）：

| 文件 | 从哪来 |
|---|---|
| `relic_kb.db` | `kb/` 流水线建的知识库 SQLite（message 表 + claim 表） |
| `claims.jsonl` | 知识库导出的断言，一行一条，字段见根目录 README |
| `config/people.json` 等 4 个 | 照 `config.example/` 抄一份改成你的：谁是谁、时区、别名、哪些线程算双人对话 |
| `personas/*.json`（可选） | 人物小传 `{"version", "text", "built_until"(epoch 秒)}`，没有就自动用普通预测器 |
| `m1_scripts/snapshot.py` | 已带，不用动 |

想把数据放别处：`set RELIC_DATA=D:\某个目录` 再启动，或者 `start.bat --data D:\某个目录`。
