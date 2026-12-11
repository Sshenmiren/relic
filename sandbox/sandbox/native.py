"""原生多轮对话模式。SYS / _txt / messages_for / kb_text 原样取自回测线程 fit_context_2026-12-03 的 backtest/native.py，
别在这里改；那边更新了就重新拷。下面的 ACTION_SYS、chat()、parse_action() 是沙盒自己加的。

格式：T 之前最近 N 条聊天按 P=user、她=assistant 排成真实对话（同一个人连发合并成一个回合，P 隔 ≥30 分钟带时间戳），
小传 + 已知事实 + 当前时间作为一条只有模型能看到的 system 消息。模型直接输出要发的消息。
"""
import re, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))
from backtest import packer                 # noqa: E402
from backtest.data import fmt_local         # noqa: E402

SYS = ('你就是下面聊天记录里的“你”（assistant 那一方），正在用手机跟 P 私聊。记录里 assistant 的每一条都是你以前亲手发出去的消息。'
       '接下来照你平时的样子回 P：可以连发几条（每条一行），可以只发一个问号、一个表情或一两个字，也可以说很长。'
       '只输出你要发出去的消息本身，不要旁白、不要动作或心理描写、不要括号说明、不要时间戳。')


def _txt(m):
    if m.kind == 'reaction':
        return m.text or '[点了表情回应]'
    if m.text:
        return m.text[:400]
    return '[图片/表情/语音]'


def messages_for(ctx, it, n_msgs, persona, kb_text):
    hist = [m for m in packer.history(ctx.d, it.T) if m.kind != 'system'][-n_msgs:]
    assert all(m.ts <= it.T for m in hist)
    turns, prev_ts = [], None
    for m in hist:
        role = 'user' if m.p == 'P' else 'assistant'
        line = _txt(m)
        if role == 'user' and (prev_ts is None or m.ts - prev_ts >= 1800):
            line = f'（{fmt_local(m.ts, "Asia/Hong_Kong")[5:16]}）' + line
        if turns and turns[-1]['role'] == role:
            turns[-1]['content'] += '\n' + line
        else:
            turns.append({'role': role, 'content': line})
        prev_ts = m.ts
    while turns and turns[0]['role'] != 'user':
        turns.pop(0)
    assert turns and turns[-1]['role'] == 'user', 'window must end with P'
    note = (f'【只有你自己知道的背景，P 看不到这段】现在是你那边 {fmt_local(it.T, "Asia/Hong_Kong")}。\n'
            f'=== 你的小传 ===\n{persona}\n\n=== 你知道的事 ===\n{kb_text}')
    return [{'role': 'system', 'content': SYS}] + turns[:-1] + [{'role': 'system', 'content': note}, turns[-1]]


def kb_text(ctx, T):
    her = lambda t: re.sub(r'(?<![A-Za-z])H(?![A-Za-z])', '你', t).replace('她', '你')
    cl = [c for c in ctx.kb.snapshot(T) if c.valid_to is None or c.valid_to > T]
    return '\n'.join(f'- {her(c.text)}' for c in cl)


# ---- 沙盒自己加的：可选让模型自己选动作 ----
ACTION_SYS = ('\n\n除了直接回消息，你也可以：只给 P 最后一条点个表情（只输出一行 [❤]，或别的表情放在方括号里），'
              '先不回、过一阵再回（只输出一行 [晚点回]），或者干脆不回（只输出一行 [不回]）。照你平时真实会做的来选。')


def parse_action(text):
    t = text.strip()
    if re.fullmatch(r'\[\s*不回\s*\]', t):
        return 'none', ''
    if re.fullmatch(r'\[\s*晚点回\s*\]', t):
        return 'later', ''
    m = re.fullmatch(r'\[\s*(\S{1,4})\s*\]', t)
    if m:
        return 'react', m.group(1)
    return 'send', t


def strip_note_for_claude(msgs):
    """Claude 的对话中间 system 消息必须紧跟在 user 后面：把背景说明挪到最后一条 P 消息之后。"""
    sys0, rest = msgs[0]['content'], msgs[1:]
    note = [m for m in rest if m['role'] == 'system']
    turns = [m for m in rest if m['role'] != 'system']
    return sys0, turns + note
