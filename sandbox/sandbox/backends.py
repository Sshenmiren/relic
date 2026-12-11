"""可插拔后端。key 只从环境变量或本机的 keys.env 读，绝不写进代码或日志。

  claude    Anthropic 官方 SDK（pip install anthropic）
  deepseek  DeepSeek 的 OpenAI 兼容接口（pip install openai）
  openai    任何 OpenAI 兼容服务：自己填 base_url / model / key 变量名
  echo      不联网的假后端，只用来检查打包和界面
"""
import json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    'claude':   dict(model='claude-opus-5-5', key_env='ANTHROPIC_API_KEY', effort='medium'),
    'deepseek': dict(model='deepseek-v4-pro', key_env='DEEPSEEK_API_KEY', base_url='https://api.deepseek.com'),
    'openai':   dict(model='', key_env='OPENAI_API_KEY', base_url=''),
    'echo':     dict(model='echo'),
}


def load_keys(path=None):
    """读 keys.env（KEY=VALUE 一行一个，# 开头是注释）。已经在环境变量里的不覆盖。"""
    home = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else ROOT
    path = path or os.path.join(home, 'keys.env')
    if not os.path.exists(path):
        return
    for line in open(path, encoding='utf-8-sig'):
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v


class Backend:
    name = '?'

    def complete(self, system, user):   # -> (text, usage dict)
        raise NotImplementedError

    def describe(self):
        return f'{self.name}:{self.model}'


class ClaudeBackend(Backend):
    name = 'claude'

    def __init__(self, model=None, effort=None, key_env=None, **_):
        import anthropic
        d = DEFAULTS['claude']
        self.model = model or d['model']
        self.effort = effort or d['effort']
        key = os.environ.get(key_env or d['key_env'])
        # 没设 key 时，SDK 也会尝试 `ant auth login` 留下的登录凭据
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self._anthropic = anthropic

    def complete(self, system, user):
        kw = dict(model=self.model, max_tokens=16000, system=system,
                  messages=[{'role': 'user', 'content': user}],
                  output_config={'effort': self.effort})
        try:
            r = self.client.beta.messages.create(betas=['server-side-fallback-2026-07-01'], fallbacks='default', **kw)
        except (TypeError, self._anthropic.BadRequestError):
            # 老版本 SDK 或该模型不支持 fallbacks 时退回普通调用
            r = self.client.messages.create(**kw)
        if r.stop_reason == 'refusal':
            raise RuntimeError('模型拒答了这一轮（stop_reason=refusal）。换个说法或换后端再试。')
        text = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
        u = r.usage
        return text, dict(model=r.model, input=u.input_tokens, output=u.output_tokens)


    def chat(self, messages, max_tokens=2000):
        """原生多轮：messages[0] 是 system，中间可以有一条背景 system 消息。"""
        from sandbox.native import strip_note_for_claude
        sys0, msgs = strip_note_for_claude(messages)
        kw = dict(model=self.model, max_tokens=max_tokens, output_config={'effort': self.effort})
        try:
            r = self.client.messages.create(system=sys0, messages=msgs, **kw)
        except self._anthropic.BadRequestError:
            # 不支持对话中间 system 消息的老模型：背景并进顶层 system
            note = '\n\n'.join(m['content'] for m in msgs if m['role'] == 'system')
            r = self.client.messages.create(system=sys0 + '\n\n' + note,
                                            messages=[m for m in msgs if m['role'] != 'system'], **kw)
        if r.stop_reason == 'refusal':
            raise RuntimeError('模型拒答了这一轮（stop_reason=refusal）。')
        text = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
        return text, dict(model=r.model, input=r.usage.input_tokens, output=r.usage.output_tokens)


class OpenAICompatBackend(Backend):
    def __init__(self, name='deepseek', model=None, base_url=None, key_env=None, **_):
        from openai import OpenAI
        d = DEFAULTS[name]
        self.name = name
        self.model = model or d['model']
        ke = key_env or d['key_env']
        key = os.environ.get(ke)
        if not key:
            raise RuntimeError(f'没找到 {ke}。把它写进 keys.env（看 README），别贴到聊天里。')
        self.client = OpenAI(api_key=key, base_url=base_url or d['base_url'] or None)
        if not self.model:
            raise RuntimeError('openai 兼容后端要指定 --model')

    def complete(self, system, user):
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=8000,
            messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
        text = r.choices[0].message.content or ''
        u = getattr(r, 'usage', None)
        return text, dict(model=r.model, input=getattr(u, 'prompt_tokens', None), output=getattr(u, 'completion_tokens', None))


    def chat(self, messages, max_tokens=500):
        r = self.client.chat.completions.create(model=self.model, max_tokens=max_tokens, temperature=0.7, messages=messages)
        u = getattr(r, 'usage', None)
        return r.choices[0].message.content or '', dict(model=r.model, input=getattr(u, 'prompt_tokens', None),
                                                         output=getattr(u, 'completion_tokens', None))


class EchoBackend(Backend):
    """离线假后端：返回一个固定格式的 JSON，用来测流程，不代表任何预测。"""
    name, model = 'echo', 'echo'

    def complete(self, system, user):
        time.sleep(0.2)
        if '辨真' in user:        # 判官提示词：离线时不打分
            return '[]', dict(model='echo', input=len(user), output=0)
        out = {"p_reply_24h": 0.5,
               "latency": {"≤2分": .1, "2-10分": .1, "10-60分": .2, "1-4时": .2, "4-24时": .2, "不回(24h)": .2},
               "reaction": {"cold": .2, "deflect": .2, "alt": .2, "accept": .2, "warm": .2},
               "n_msgs": 1,
               "examples": [{"text": "（离线测试）嗯", "p": .5, "why": "echo 后端"},
                            {"text": "（离线测试）哈哈 / 等下", "p": .3, "why": "echo 后端"},
                            {"text": "（离线测试）？", "p": .2, "why": "echo 后端"}],
               "uncertainty": "这是离线假后端"}
        return json.dumps(out, ensure_ascii=False), dict(model='echo', input=len(user), output=0)


def _echo_chat(self, messages, max_tokens=500):
    import random
    return random.choice(['（离线测试）嗯\n好', '（离线测试）？', '[❤]', '[晚点回]']), dict(model='echo', input=len(str(messages)), output=0)


EchoBackend.chat = _echo_chat


def make(name, **kw):
    load_keys()
    kw = {k: v for k, v in kw.items() if v}
    if name == 'claude':
        return ClaudeBackend(**kw)
    if name in ('deepseek', 'openai'):
        return OpenAICompatBackend(name, **kw)
    if name == 'echo':
        return EchoBackend()
    raise ValueError(f'未知后端 {name}')
