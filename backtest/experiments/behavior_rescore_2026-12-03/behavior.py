"""Behavior-only scoring (user rule: off-chat content is out of scope; fit personality + behavior only).
For each item the judge sees the context, her real reply and the 3 sampled candidates of one arm, and scores each
candidate 0-3 on HOW she responds (act type, stance, engagement/length/burst, tone), explicitly ignoring the specific
facts/names/events. It also flags whether the real reply's content hinges on off-chat information."""
import json, re, random
from . import prompts

JUDGE_B = """你是聊天行为标注员。每个条目有一段私聊上下文（P 和“她”）、她接下来真实的回复，以及三条候选回复 A/B/C。

请只比较“行为方式”，**不比较具体内容**：
- 回应类型：直接回答 / 反问 / 拒绝 / 调侃互损 / 附和接梗 / 只点表情或发表情 / 转话题 / 解释 / 撒娇关心 等
- 态度档位：{tier_def}
- 投入度：发几条、多长、是认真展开还是一两个字
- 情绪语气：开心、无奈、不耐烦、惊讶、慌乱、平淡……
具体的人名、事情、地点、原因、细节完全不算分：候选说“在外面”而真实是“我在和tmt”，只要都是“说明自己在忙/跟别人在一起、语气平淡、短”，就算行为一致。
数据是合成的，反讽和互损多，按真实意图判断。

对每个条目输出：
- offchat：真实回复的具体内容是否主要取决于上下文里看不到的信息（她线下刚发生的事、没提过的人或安排等），true/false
- A/B/C：每条候选的行为相似分 0-3（3=回应类型、态度、投入度、语气都一致；2=大方向一致、有一项明显不同；1=只有一项沾边；0=完全不同或相反）

只输出 JSON 数组：[{{"item": "条目id", "offchat": false, "A": 2, "B": 1, "C": 3}}]

{items}
"""


def score_arm(ctx, tag, samples, batch=6):
    """samples: {item: [text, text, text]} -> {item: dict(bsim=mean, offchat=bool)}"""
    ks = sorted(k for k, ss in samples.items() if ss and all(ss))
    jobs = {}
    for b in range(0, len(ks), batch):
        blocks = []
        for k in ks[b:b + batch]:
            an = ctx.ans[k]
            cl = lambda s: ' / '.join(x.strip() for x in str(s).splitlines() if x.strip())[:300]
            blocks.append('\n'.join([f'### 条目 {k}', '上下文：', *an['context'], f"真实回复：{' / '.join(an['reply'])[:300]}",
                                     *(f'{L}. {cl(s)}' for L, s in zip('ABC', samples[k]))]))
        jobs[f'bjudge__{tag}__b{b // batch:02d}'] = JUDGE_B.format(tier_def=prompts.TIER_DEF.replace('\n', ' '), items='\n\n'.join(blocks))
    res = ctx._cached(jobs, 'judge')
    out = {}
    for txt in res.values():
        try:
            arr = json.loads(re.search(r'\[.*\]', txt, re.S).group(0))
        except Exception:
            continue
        for r in arr:
            k = r.get('item')
            vals = [r.get(L) for L in 'ABC' if isinstance(r.get(L), (int, float))]
            if k in samples and vals:
                out[k] = dict(bsim=sum(vals) / len(vals), offchat=bool(r.get('offchat')))
    return out


def pack_samples(ctx, tag, ids, ns=3):
    import os
    out = {}
    for k in ids:
        ss = []
        for j in range(ns):
            f = os.path.join(ctx.state, 'outputs', f'pred__{tag}__s{j}__{k}.txt')
            try:
                p = json.loads(re.search(r'\{.*\}', open(f, encoding='utf-8').read(), re.S).group(0))
                ss.append(max(p['examples'], key=lambda e: e.get('p', 0))['text'])
            except Exception:
                ss.append(None)
        out[k] = ss
    return out


def native_samples(ctx, tag, ids, ns=3):
    import os
    out = {}
    for k in ids:
        ss = []
        for j in range(ns):
            f = os.path.join(ctx.state, 'outputs', f'native__{tag}__s{j}__{k}.txt')
            ss.append(open(f, encoding='utf-8').read().strip() if os.path.exists(f) else None)
        out[k] = ss
    return out
