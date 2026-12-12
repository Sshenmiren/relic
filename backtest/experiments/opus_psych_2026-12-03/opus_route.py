"""Stage 2: DeepSeek predicts each val item using a psych model (Opus or static portrait) + ALL raw chat from cutoff W to T."""
import sys, os, json, re, random, math
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, fit3, behavior, packer, prompts, ds_backend
from backtest.fit5 import FORB
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
val = c.cfg['val']
W = json.load(open('/root/sealed/meta.json'))['W']
PSY = '''你是一名心理学研究者，在做行为预测实验（材料是合成的虚构聊天）。下面先给你一份关于"她"的心理模型（只用截止时间之前的资料写成），再给你截至此刻的全部材料。P 刚发了消息，最后一条之后 P 不再说话。

请按这个顺序推理：
1. 她此刻的处境和心理状态：在干嘛、情绪、对 P 的感觉、这几句激活了心理模型里的哪些需求/防御/触发点。
2. 据此推她接下来的行为：回不回、多快、什么姿态、连发几条、大概说什么。

注意：心理模型是倾向不是剧本，和材料冲突时以材料为准；材料里没有的事当作不知道，不要编。不要高估她的负面情绪。只用这里的内容。

=== 心理模型 ===
{model}

反应档位定义（她回了的前提下）：
{tier_def}

只输出一个 JSON 对象，不要任何别的文字：
{{
  "state": "第 1 步的分析（3-5 句）",
  "inner": "她看到消息时心里的第一反应（一句话）",
  "p_reply_24h": 0到1,
  "latency": {{"≤2分": p, "2-10分": p, "10-60分": p, "1-4时": p, "4-24时": p, "不回(24h)": p}},
  "reaction": {{"cold": p, "deflect": p, "alt": p, "accept": p, "warm": p}},
  "n_msgs": 整数,
  "examples": [
    {{"text": "她最可能回的原话（多条用 / 隔开，用她平时的口吻、繁简、粤语、表情习惯）", "p": 概率, "why": "一句话"}},
    {{"text": "...", "p": ..., "why": "..."}},
    {{"text": "...", "p": ..., "why": "..."}}
  ]
}}
各组概率分别加起来等于 1。

=== 截至现在的材料 ===
{packet}'''

def n_since(it):
    return sum(1 for m in packer.history(c.d, it.T) if m.kind != 'system' and m.ts >= W)

def jobs(tag, model):
    J = {}
    for k in val:
        it = c.items[k]
        text, mt = packer.build(c.d, c.kb, it, 'full', rules=[], recent_n=(200 if SHORT else max(200, n_since(it))))
        packer.assert_point_in_time(mt, text, FORB)
        pr = PSY.format(model=model, tier_def=prompts.TIER_DEF, packet=text)
        for j in range(3):
            J[f'pred__{tag}__s{j}__{k}'] = pr
    return J

arm = sys.argv[1]
SHORT = arm.endswith('200')
if arm == 'static':
    model = json.load(open('/root/relic/fit4/persona_v3static.json'))
    model = model.get('text') or model.get('persona') or json.dumps(model, ensure_ascii=False)
    model = '（这份小传是用第二人称写给她本人的，文中的“你”就是她）\n' + model
    tag = 'or_val_static'
else:
    model = open('/root/sealed/stage1/psych_model.md').read(); tag = 'or_val_opus' + ('200' if SHORT else '')
c._cached(jobs(tag, model), 'predictor')
print(tag, ds_backend.USAGE)
