"""本地网页：python -m sandbox.server  然后浏览器开 http://127.0.0.1:8765
只监听本机 127.0.0.1，局域网里别人连不上。"""
import argparse, json, os, sys, threading, traceback, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sandbox import engine, backends   # noqa: E402

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')
STATE = dict(world=None, session=None, backends={}, args=None)
LOCK = threading.Lock()


def get_backend(name, model=None):
    a = STATE['args']
    key = (name, model or '')
    if key not in STATE['backends']:
        kw = {}
        if name == 'claude':
            kw = dict(model=model or a.claude_model, effort=a.effort)
        elif name == 'deepseek':
            kw = dict(model=model or a.deepseek_model)
        elif name == 'openai':
            kw = dict(model=model or a.openai_model, base_url=a.openai_base_url)
        STATE['backends'][key] = backends.make(name, **kw)
    return STATE['backends'][key]


def state():
    S = STATE['session']
    if not S:
        return dict(started=False)
    return dict(started=True, clock=S.clock(), chat=S.view(60), last_pred=S.last_pred,
                narratives=S.with_narratives, n_new=len(S.added))


def api(path, body):
    W, S = STATE['world'], STATE['session']
    if path == '/api/info':
        lo, hi = W.range()
        ends = W.p_turn_ends
        return dict(first=engine.fmt_local(lo, W.tz_h), last=engine.fmt_local(hi, W.tz_h), tz=W.tz_h,
                    n_turn_ends=len(ends), default_backend=STATE['args'].backend,
                    models=dict(claude=STATE['args'].claude_model, deepseek=STATE['args'].deepseek_model))
    if path == '/api/state':
        return state()
    if path == '/api/start':
        T = engine.parse_local(body['cutoff'], W.tz_h)
        if body.get('snap', True):
            # 吸附到不晚于 T 的最近一个“P 刚说完、等她回”的时刻
            import bisect
            k = bisect.bisect_right(W.p_turn_ends, T)
            if k:
                T = W.p_turn_ends[k - 1]
        STATE['session'] = engine.Session(W, T, with_narratives=bool(body.get('narratives')), seed=body.get('seed'),
                                          mode=body.get('mode') or 'auto', native_n=int(body.get('native_n') or 200),
                                          native_actions=bool(body.get('native_actions')))
        return state()
    if path == '/api/reset':
        STATE['session'] = None
        return state()
    if not S:
        raise ValueError('先选截止时刻开一局')
    if path == '/api/send':
        for line in str(body.get('text', '')).split('\n'):
            S.send(line)
    elif path == '/api/wait':
        S.wait(float(body.get('seconds', 0)))
    elif path == '/api/predict':
        S.predict(get_backend(body.get('backend') or STATE['args'].backend, body.get('model')))
    elif path == '/api/advance':
        r = S.advance(pick=body.get('pick'), force_no_reply=bool(body.get('no_reply')))
        return dict(state(), advance=r)
    elif path == '/api/her':
        S.her_says(body.get('text', ''), float(body.get('after_s', 0)))
    elif path == '/api/undo':
        S.undo()
    elif path == '/api/packet':
        if S.native:
            ms = S.native_messages()
            name = {'system': '【系统 / 只有模型看得到】', 'user': '【我】', 'assistant': '【她（模型以为是自己发的）】'}
            return dict(packet='\n\n'.join(name[m['role']] + '\n' + m['content'] for m in ms))
        return dict(packet=S.packet())
    elif path == '/api/reality':
        return dict(reality=S.reality(int(body.get('n', 15))))
    else:
        raise ValueError('unknown ' + path)
    return state()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype='application/json; charset=utf-8'):
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            return self._send(200, open(os.path.join(WEB, 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
        if self.path.startswith('/api/'):
            return self._api({})
        self._send(404, {'error': 'not found'})

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        body = json.loads(self.rfile.read(n) or b'{}')
        self._api(body)

    def _api(self, body):
        try:
            with LOCK:
                out = api(self.path, body)
            self._send(200, out)
        except Exception as e:
            traceback.print_exc()
            self._send(400, {'error': f'{type(e).__name__}: {e}'})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default='deepseek', choices=['claude', 'deepseek', 'openai', 'echo'])
    ap.add_argument('--claude-model', default=backends.DEFAULTS['claude']['model'])
    ap.add_argument('--effort', default='medium', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    ap.add_argument('--deepseek-model', default=backends.DEFAULTS['deepseek']['model'])
    ap.add_argument('--openai-model', default='')
    ap.add_argument('--openai-base-url', default='')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--data', default=engine.DATA, help='数据目录（relic_kb.db / claims.jsonl / config/ / personas/）')
    a = ap.parse_args()
    STATE['args'] = a
    print('加载数据……')
    need = [os.path.join(a.data, 'relic_kb.db'), os.path.join(a.data, 'claims.jsonl'), os.path.join(a.data, 'config', 'people.json')]
    miss = [x for x in need if not os.path.exists(x)]
    if miss:
        print('数据还没放进来，缺：\n  ' + '\n  '.join(miss))
        print('仓库里故意不带任何聊天数据。按 sandbox/data/README.md 把你自己的 relic_kb.db、claims.jsonl、config/ 放进去再启动。')
        input('按回车退出') if getattr(sys, 'frozen', False) else None
        sys.exit(1)
    STATE['world'] = engine.World(a.data)
    url = f'http://127.0.0.1:{a.port}'
    print(f'好了，浏览器打开 {url}  （Ctrl+C 退出；退出后本局内容全部清空）')
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()


if __name__ == '__main__':
    main()
