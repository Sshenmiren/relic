"""Pluggable model backends. The loop only ever calls `backend.run(jobs)` with {job_id: prompt_text}
and gets {job_id: reply_text} back for the jobs that are finished.

  queue            write prompts to <dir>/todo/<id>.txt; something outside (Claude Code subagents, a person,
                   another tool) writes <dir>/done/<id>.json. Non-blocking: unfinished jobs are just missing.
  py:module:func   call func(prompt:str, role:str) -> str in-process (e.g. the sandbox thread's Claude/DeepSeek
                   BYOK client). role is 'predictor' | 'judge' | 'optimizer' so a backend can route models.
  fake             deterministic offline stand-in for plumbing tests (no model, no cost).
"""
import os, json, importlib, hashlib, random, re


class QueueBackend:
    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, 'todo'), exist_ok=True)
        os.makedirs(os.path.join(root, 'done'), exist_ok=True)

    def run(self, jobs, role='predictor'):
        out = {}
        for jid, prompt in jobs.items():
            done = os.path.join(self.root, 'done', jid + '.json')
            if os.path.exists(done):
                out[jid] = open(done, encoding='utf-8').read()
            else:
                open(os.path.join(self.root, 'todo', jid + '.txt'), 'w', encoding='utf-8').write(prompt)
        return out


class PyBackend:
    def __init__(self, spec):
        mod, fn = spec.split(':', 1)
        self.fn = getattr(importlib.import_module(mod), fn)

    def run(self, jobs, role='predictor', workers=16):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            futs = {jid: ex.submit(self.fn, p, role) for jid, p in jobs.items()}
            return {jid: f.result() for jid, f in futs.items()}


class FakeBackend:
    """Offline stand-in. Predictor: random-but-valid JSON. Judge: random labels. Optimizer: one generic rule."""
    def run(self, jobs, role='predictor'):
        out = {}
        for jid, p in jobs.items():
            rng = random.Random(hashlib.md5(jid.encode()).hexdigest())
            if role == 'predictor':
                r = [rng.random() for _ in range(5)]; s = sum(r)
                out[jid] = json.dumps({'p_reply_24h': 0.9, 'latency': {'≤2分': .7, '2-10分': .1, '10-60分': .1, '1-4时': .05, '4-24时': .03, '不回(24h)': .02},
                                       'reaction': dict(zip(['cold', 'deflect', 'alt', 'accept', 'warm'], [x / s for x in r])),
                                       'n_msgs': 1, 'examples': [{'text': '好啊', 'p': .5, 'why': 'fake'}, {'text': '？', 'p': .3, 'why': 'fake'}, {'text': '哈哈', 'p': .2, 'why': 'fake'}]}, ensure_ascii=False)
            elif role == 'judge':
                ids = re.findall(r'### 条目 (\S+)', p)
                out[jid] = json.dumps([{'item': i, 'tier': rng.choice(['accept', 'deflect', 'warm']), 'tier_conf': .7, 'warmth': 0,
                                        'cand': {'A': {'sim': rng.randint(0, 3), 'warmth': 0}}, 'real_guess': 'X', 'real_conf': .6} for i in ids])
            elif '当前小传' in p:
                ids = re.findall(r'【(i[0-9a-f]{8})】', p)[:4]
                cur = p.split('当前小传：\n', 1)[1].split('\n\n本轮训练集', 1)[0]
                out[jid] = json.dumps({'diagnosis': 'fake', 'changes': [{'what': '加一句冷淡倾向', 'evidence': ids}],
                                       'persona': cur + '她有时会突然冷下来。'}, ensure_ascii=False)
            elif '只输出小传正文' in p:
                out[jid] = '她是个嘴硬心软的中学生，说话短，爱用表情。（fake）'
            else:
                ids = re.findall(r'【(i[0-9a-f]{8})】', p)[:3]
                out[jid] = json.dumps({'edits': [{'op': 'add', 'text': '她回复通常很短，常用一两个字或问号接话', 'evidence': ids,
                                                  'why': 'fake optimizer'}]}, ensure_ascii=False)
        return out


def get(spec, root):
    if spec == 'fake':
        return FakeBackend()
    if spec.startswith('py:'):
        return PyBackend(spec[3:])
    return QueueBackend(root)
