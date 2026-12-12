"""DeepSeek backend for the fit loop / backtest:  --backend py:backtest.ds_backend:call
Key: env DEEPSEEK_API_KEY, or the file named by DEEPSEEK_KEY_FILE. Never written anywhere by this module.
Roles: predictor/judge -> deepseek-chat ; optimizer -> deepseek-reasoner (harder reasoning).
Uses only the standard library. Retries with backoff; returns '' on persistent failure (the loop treats it as unparsable).
"""
import json, os, time, urllib.request

URL = 'https://api.deepseek.com/chat/completions'
MODELS = {'predictor': 'deepseek-chat', 'judge': 'deepseek-chat', 'optimizer': 'deepseek-reasoner'}
USAGE = {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0}


def _key():
    k = os.environ.get('DEEPSEEK_API_KEY')
    if not k and os.environ.get('DEEPSEEK_KEY_FILE'):
        k = open(os.environ['DEEPSEEK_KEY_FILE']).read().strip()
    if not k:
        raise RuntimeError('set DEEPSEEK_API_KEY or DEEPSEEK_KEY_FILE')
    return k


def call(prompt, role='predictor', retries=4):
    body = {'model': MODELS.get(role, 'deepseek-chat'), 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': 2000 if role != 'optimizer' else 32000}
    if role != 'optimizer':
        body['temperature'] = float(os.environ.get('DS_PRED_TEMP', '0.7')) if role == 'predictor' else 0.0
        body['response_format'] = {'type': 'json_object'} if role == 'predictor' else None
        if body['response_format'] is None:
            del body['response_format']
    data = json.dumps(body).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data, {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + _key()})
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.loads(r.read())
            u = out.get('usage', {})
            USAGE['calls'] += 1
            USAGE['prompt_tokens'] += u.get('prompt_tokens', 0)
            USAGE['completion_tokens'] += u.get('completion_tokens', 0)
            return out['choices'][0]['message']['content'] or ''
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                print(f'[ds_backend] {role} failed: {type(e).__name__}')
                return ''
            time.sleep(2 ** i * 3)
