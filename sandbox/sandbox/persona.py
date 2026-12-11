"""人物小传（画像）模式。ROLEPLAY 和 to_second_person 原样取自回测线程 fit_persona_2026-12-03 的 backtest/fit3.py，
别在这里改；回测那边更新了就重新拷。

小传放在 data/personas/*.json，格式 {"version", "text", "built_until"(epoch 秒)}。
每局按截止时刻 T 选 built_until <= T 的最新一版；一版都没有就退回普通预测器。
"""
import glob, json, os, re

ROLEPLAY = """下面是一份写给你的人物小传。你就是小传里的这个人。你的手机上刚收到 P 发来的消息。
先用你自己的身份和心态在心里过一遍：你此刻大概在干嘛、心情怎样、对 P 现在是什么感觉、看到这几句的第一反应。然后如实写下你接下来会怎么做。

注意：
1. 照你真实会做的来，不是陪聊，也不用表现得讨人喜欢。你平时会敷衍、晚回、不回、跳话题、阴阳怪气，就照实来。
2. 小传写的是你的倾向，不是剧本；小传和下面的材料冲突时，以材料为准。材料里没有的事当作不知道，不要编。
3. 不要搜索或打开任何其他文件，只用这里的内容。

=== 你的小传 ===
{persona}

反应档位定义（你回了的前提下）：
{tier_def}

只输出一个 JSON 对象，不要任何别的文字：
{{
  "inner": "你看到消息时心里的第一反应（一句话）",
  "p_reply_24h": 0到1，24小时内你回不回,
  "latency": {{"≤2分": p, "2-10分": p, "10-60分": p, "1-4时": p, "4-24时": p, "不回(24h)": p}},
  "reaction": {{"cold": p, "deflect": p, "alt": p, "accept": p, "warm": p}},
  "n_msgs": 你这一轮大概连发几条（整数）,
  "examples": [
    {{"text": "你最可能回的原话（多条用 / 隔开，用你平时的口吻、繁简、粤语、表情习惯）", "p": 概率, "why": "一句话"}},
    {{"text": "...", "p": ..., "why": "..."}},
    {{"text": "...", "p": ..., "why": "..."}}
  ]
}}
各组概率分别加起来等于 1。

=== 截至现在的材料（“你”就是你；最后一条之后 P 不再说话） ===
{packet}
"""

BUILDER = """下面是一段长期私聊里某个人（下文称“你”）的资料：从聊天里提取并核实过的事实，以及你在不同日子的真实聊天片段（P 说一句、你回一句）。
请写一份“人物小传”，用第二人称直接写给她本人看：通篇用“你”，比如“你是……”“你说话……”，不要出现“她”指她自己。读的人会把自己当成你，按你的方式回消息。

要求：
1. 用自然的中文段落写，像写小说人物设定，不要写成 if-else 规则清单。{max_len} 字以内。
2. 要写到：你是个什么样的人、在意什么；你怎么说话（长短、繁简/粤语、口头禅、表情、连发习惯）；
   被调侃、被追问、被关心、被夸、被要求做事、觉得尴尬或愧疚时你一般怎么反应；你和 P 的关系是怎么一路变过来的、到资料末尾是什么状态；你回消息的节奏。
3. 只写资料能支持的东西。不确定的写“似乎”“有时”。
4. 不要大段引用某一次的原话；只有她经常说的口头禅可以写进去。
5. 资料是合成剧情，反讽和互损很多，按真实意图理解，不要按字面。
6. 不要评价 P 该怎么做，不要写任何关于“预测”“项目”的字样。

=== 已核实的事实（截至 {asof}） ===
{facts}

=== 你的聊天片段（按时间抽样） ===
{samples}

只输出小传正文。
"""

OPTIMIZER = """你在改进一份“人物小传”。有个模型每次读这份小传，再读截至某一刻的聊天材料，代入“她”来预测她下一句怎么回。
下面是这一轮在【训练集】上的预测和真实回复对照（只有训练集，验证集和测试集你看不到）。你的任务：改写小传，让模型以后在**没见过的新对话**上更像她。

硬约束（脚本会检查，不满足就整轮作废）：
1. 新小传仍然是自然段落的人物描写，通篇第二人称“你”（对照里的“她”就是小传里的“你”），不能变成规则清单或针对某条消息的补丁。{max_len} 字以内。
2. 最多做 3 处实质修改。每处修改必须列出至少 3 个支持它的训练条目编号（evidence），来自至少 2 个不同的日子。
3. 不要把某次真实回复的原话抄进小传；只有她经常说的口头禅可以写。
4. 如果误差看起来是随机的、没有共同模式，就少改或不改（changes 留空）。乱改会在验证集上被打回。
5. 注意区分“模型没读懂她这个人”和“这条回复本来就没法从材料里猜到”（比如取决于她当时线下在干嘛）。后者不要硬改小传。

当前小传：
{persona}

本轮训练集对照（每条：上下文末尾、模型以她身份的心理活动、模型预测档位和首选原话、真实档位和真实回复、判官相似分 0-3）：
{digest}

整体统计：{stats}

不要搜索或打开任何其他文件。只输出一个 JSON 对象：
{{"diagnosis": "一两句话：模型理解她时最主要的偏差", "changes": [{{"what": "改了什么", "evidence": ["i1234abcd", ...]}}], "persona": "完整的新小传（不改就原样返回）"}}
"""


def to_second_person(packet):
    """Rewrite the packet so HER is "你". Only speaker labels and sections that are ABOUT her are changed;
    message contents in the chat/retrieval sections keep their own 她 (it may be a third person)."""
    out = []
    for sec in packet.split('\n\n## '):
        head = sec.split('\n', 1)[0].lstrip('# ')
        if any(head.startswith(h) for h in ('已知背景', '两人最近的互动数据', '她的说话习惯', '现在')):
            sec = sec.replace('她', '你')
        else:
            sec = re.sub(r'(^|\n)她: ', r'\1你: ', sec)
            sec = sec.replace('她的时间', '你的时间').replace('] 她: ', '] 你: ')
        out.append(sec)
    return '\n\n## '.join(out)


def load_all(data_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(data_dir, 'personas', '*.json'))):
        p = json.load(open(f, encoding='utf-8'))
        if p.get('text') and p.get('built_until'):
            p['file'] = os.path.basename(f)
            out.append(p)
    return sorted(out, key=lambda p: p['built_until'])


def as_of(personas, T):
    ok = [p for p in personas if p['built_until'] <= T]
    return ok[-1] if ok else None
