"""给回测拟合循环用的直连后端：  --backend py:sandbox.bt_hook:call
（运行前把 relic_sandbox 目录放进 PYTHONPATH，或在该目录下运行。）

按角色路由，用环境变量改：
  RELIC_PREDICTOR  默认 deepseek:deepseek-v4-pro
  RELIC_JUDGE      默认 deepseek:deepseek-flash
  RELIC_OPTIMIZER  默认 deepseek:deepseek-v4-pro
格式 后端:模型，后端 = claude | deepseek | openai | echo。比如 RELIC_PREDICTOR=claude:claude-sonnet-5-5
key 从环境变量或 relic_sandbox/keys.env 读。失败重试 3 次，仍失败返回 ''（循环会当作无法解析）。
"""
import os, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sandbox import backends            # noqa: E402

ROUTE = {'predictor': 'deepseek:deepseek-v4-pro', 'judge': 'deepseek:deepseek-flash', 'optimizer': 'deepseek:deepseek-v4-pro'}
SYSTEM = {'predictor': '你是一个行为预测器，只根据用户消息里给的材料做推断。不要扮演任何人，不要安慰或讨好任何人。只输出要求的 JSON。',
          'judge': '你是聊天标注员。只输出要求的 JSON。',
          'optimizer': '按用户消息里的要求修改规则卡。只输出要求的 JSON。'}
USAGE = {}
_cache, _lock = {}, threading.Lock()


def _backend(role):
    spec = os.environ.get('RELIC_' + role.upper()) or ROUTE.get(role, ROUTE['predictor'])
    with _lock:
        if spec not in _cache:
            name, _, model = spec.partition(':')
            _cache[spec] = backends.make(name, model=model or None)
        return _cache[spec]


def call(prompt, role='predictor', retries=3):
    be = _backend(role)
    for i in range(retries):
        try:
            text, u = be.complete(SYSTEM.get(role, SYSTEM['predictor']), prompt)
            with _lock:
                r = USAGE.setdefault(be.describe(), {'calls': 0, 'input': 0, 'output': 0})
                r['calls'] += 1; r['input'] += u.get('input') or 0; r['output'] += u.get('output') or 0
            return text
        except Exception as e:   # noqa: BLE001
            print(f'[bt_hook] {role} {be.describe()} {type(e).__name__}: {str(e)[:160]}')
            time.sleep(3 * 2 ** i)
    return ''
