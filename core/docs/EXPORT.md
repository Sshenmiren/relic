# 怎么准备数据

建一个文件夹（比如 `case_rain/`），放进去：

## 1. people.yaml
```yaml
me:
  names: [你的微信昵称, 你的IG显示名]      # 导出里你出现的所有名字
  tz: America/Los_Angeles
target:
  names: [她的微信昵称/备注名, 她的IG显示名]
  tz: Asia/Hong_Kong
  aliases: [她, 你前任, 小名]             # 你和朋友聊她时会用的称呼（代词命中默认低置信度）
others:                                   # 第三方聊天里的朋友（可选）
  - {names: [老王], tz: America/Los_Angeles}
# 作息推错了可以手动覆盖：sleep_hours: [1,2,3,4,5,6,7,8]
```

## 2. 聊天导出
- **Instagram**：设置 → 账户中心 → 下载你的信息 → 只勾"消息" → **格式选 JSON**（不要 HTML）→ 时间范围选"全部"。解压后找到 `messages/inbox/<她的名字_数字>/` 这个文件夹，整个放进来。
- **微信**：官方没有导出功能，用第三方导出工具（留痕 / MemoTrace 之类）导成 **CSV**（首选，带 unix 时间戳），或者 TXT / HTML。通话记录、撤回提示尽量保留。
- **和朋友聊她的记录**：同样导出，放进来。

## 3. sources.yaml
```yaml
- {path: wechat_她.csv, platform: wechat, kind: direct}
- {path: inbox/her_123456, platform: instagram, kind: direct}
- {path: wechat_老王.csv, platform: wechat, kind: third_party}
# TXT/HTML 导出没有 unix 时间戳时，要写导出那台手机当时的时区：
# - {path: wechat_她.txt, platform: wechat, kind: direct, export_tz: America/Los_Angeles}
```

### 3b. 微信 JSON、IG 压缩包 / 整个 inbox
```yaml
- {path: messages.json, platform: wechat, kind: direct}      # {"messages":[...]}；缺开头的 "{" 也能读（报告里记一条格式问题）
- {path: instagram_export.zip, platform: instagram, kind: direct}   # 只读 message_*.json，图片/视频不打开，只计数
- {path: inbox/, platform: instagram, kind: direct}           # 一个文件夹里有很多对话线程
```
- 微信 JSON 里 `renderType: system`（撤回、打招呼提示等）不算任何人的发言；serverId 重复的丢弃并计数。
- IG 里对方常显示成 "Instagram 用户"，所以要靠线程角色（下面的 threads.yaml）区分谁是谁；导出所有者自动识别（忽略占位名），你的小号写进 `me.names`。

## 3c. threads.yaml（可选，每个对话线程的角色，key = IG 线程文件夹名 / 微信 conversationUsername）
```yaml
instagramyonghu_000000000000001: {role: target, evidence: "给出了她的地址", confidence: 0.9, handle: her_acc}
instagramyonghu_000000000000002: {role: spam, evidence: "搭讪机器人", confidence: 0.97}
instagramyonghu_000000000000003: {role: exclude, evidence: "不明", confidence: 0.3}
instagramyonghu_000000000000004: {role: other}      # 第三方聊天（会扫描里面提到 TA 的片段）
```
`target` 进双人指标；`spam` / `exclude` 入库但不进任何双人指标，报告第 7 节列出；没写的线程如果认不出对方名字，会标"未分类"。

## 3d. people.yaml 的扩展字段
```yaml
me:
  names: [我的昵称, wxid_xxx, ig_main, ig_alt]          # 所有小号都写进来
  tz: America/Los_Angeles
  tz_periods: [{from: 2025-03-01, to: 2025-05-31, tz: Asia/Hong_Kong}]   # 出差/搬家：这段时间按这个时区算当地时间（含首尾日）
  aliases: [别人怎么称呼你]
suspect_gap_days: 7                      # 双人记录里连续这么多天没消息，先当导出缺失（不算沉默）
coverage_gaps:                           # 你确认"这段聊天没导出"（不算沉默）；不带时区的时间按 UTC
  - {from: 2025-06-10T08:00, to: 2025-06-12T20:00, evidence: "换手机那几天没导出"}
confirmed_real_silence:                  # 你确认"这段真的没聊"：算沉默，不会被自动当缺口
  - {from: 2025-01-05, to: 2025-02-07}
third_parties:                           # 第三方别名表：别名 → 人
  LAOLI: {label: laoli, aliases: [laoli, 李四, ls], confirmed: true, evidence: "用户确认"}
```
`coverage.yaml` 和 `third_parties.yaml` 可以单独放（内容同上）。

## 3e. narratives.yaml / narratives.json（可选，你口述的、导出里缺的事件）
```yaml
- {id: N1, window_from: 2025-06-10T08:00, window_to: 2025-06-12T20:00, event: "线下见了一面", actors: [H, P],
   source: user_recollection, confidence: 0.6, known_at: 2025-07-01T00:00Z, audience: 朋友, corroboration: "6/12 聊天", note: ""}
```
单独存放（`narratives` 表），不是聊天消息，报告第 9 节列出，默认不进入推演。

## 4. profile.yaml（可选，她的基本资料）
```yaml
- {field: 生日, value: 2000-01-01}
- {field: 学校, value: 某大学, note: 她自己说的}
- {field: 家庭, value: 独生子女, note: 听她朋友说的}
```
`note` 写清楚你是从哪知道的，会影响置信度。

## 5. 运行
```bash
python scripts/m0.py case_rain
```
产出 `case_rain/out/m0_report.md`（体检报告）和 `case_rain/relic.db`（本地数据库）。

**隐私**：数据只在本地处理。`case_*` 文件夹不要提交进 git（`.gitignore` 已经排除了）。
