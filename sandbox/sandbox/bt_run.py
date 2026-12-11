"""让回测的同一批切点跑在不同后端上，好比较 Claude 和 DeepSeek 谁更像她。

回测本身（选切点、打包、打分）还是回测框架的代码，这里只替代“起子 agent 跑提示词”那一步。

  # 1. 用回测框架生成提示词（只做一次）
  python -m backtest.run prepare --db data/relic_kb.db --config data/config --claims data/claims.jsonl --out runs/base --n 40
  # 2. 每个后端复制一份目录，各自跑预测
  python -m sandbox.bt_run fork --src runs/base --dst runs/claude
  python -m sandbox.bt_run fork --src runs/base --dst runs/deepseek
  python -m sandbox.bt_run predict --out runs/claude   --backend claude
  python -m sandbox.bt_run predict --out runs/deepseek --backend deepseek
  # 3. 盲评：两边都用同一个判官（默认 Claude Sonnet），保证公平
  python -m backtest.run judge-prepare --out runs/claude
  python -m sandbox.bt_run judge --out runs/claude
  python -m backtest.run score --db data/relic_kb.db --config data/config --out runs/claude
  （deepseek 同样三步）
  # 4. 对比
  python -m sandbox.bt_run compare runs/claude runs/deepseek
"""
import argparse, glob, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'vendor'))
from sandbox import backends            # noqa: E402
from sandbox.engine import SYSTEM       # noqa: E402

JUDGE_SYSTEM = '你是聊天标注员。只输出要求的 JSON。'


def run_dir(src, dst, be, system, workers):
    os.makedirs(dst, exist_ok=True)
    todo = [f for f in sorted(glob.glob(os.path.join(src, '*.txt')))
            if not os.path.exists(os.path.join(dst, os.path.basename(f)[:-4] + '.json'))]
    print(f'{be.describe()}: {len(todo)} 个待跑（已跑过的跳过）')
    log = []

    def one(f):
        name = os.path.basename(f)[:-4]
        for attempt in range(3):
            try:
                t = time.time()
                text, usage = be.complete(system, open(f, encoding='utf-8').read())
                open(os.path.join(dst, name + '.json'), 'w', encoding='utf-8').write(text)
                log.append(dict(name=name, sec=round(time.time() - t, 1), **usage))
                print('  ok', name)
                return
            except Exception as e:
                print('  重试', name, type(e).__name__, str(e)[:200])
                time.sleep(3 * (attempt + 1))
        print('  失败', name)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    with open(os.path.join(os.path.dirname(dst.rstrip('/\\')), 'usage_log.jsonl'), 'a', encoding='utf-8') as fo:
        for r in log:
            fo.write(json.dumps(dict(r, backend=be.describe(), dir=os.path.basename(dst)), ensure_ascii=False) + '\n')


def cmd_fork(a):
    os.makedirs(a.dst, exist_ok=True)
    for n in ('prompts',):
        if os.path.exists(os.path.join(a.dst, n)):
            shutil.rmtree(os.path.join(a.dst, n))
        shutil.copytree(os.path.join(a.src, n), os.path.join(a.dst, n))
    for n in ('answers.json', 'manifest.json'):
        shutil.copy(os.path.join(a.src, n), os.path.join(a.dst, n))
    print('ok', a.dst)


def cmd_predict(a):
    be = backends.make(a.backend, model=a.model, effort=a.effort, base_url=a.base_url)
    json.dump(dict(backend=be.describe()), open(os.path.join(a.out, 'backend.json'), 'w'))
    run_dir(os.path.join(a.out, 'prompts'), os.path.join(a.out, 'predictions'), be, SYSTEM, a.workers)


def cmd_judge(a):
    be = backends.make(a.backend or 'claude', model=a.model or 'claude-sonnet-5-5', effort=a.effort or 'low')
    run_dir(os.path.join(a.out, 'judge_prompts'), os.path.join(a.out, 'judge'), be, JUDGE_SYSTEM, a.workers)


def cmd_compare(a):
    keys = ['tier_hit', 'tier_baseline_hit', 'tier_logloss', 'judge_sim', 'chrf_top', 'discrim_correct',
            'bias_mv', 'bias_warmth', 'bias_p_reply', 'llm_lat_logloss', 'stat_lat_logloss']
    cols = []
    for d in a.dirs:
        s = json.load(open(os.path.join(d, 'score.json')))
        b = json.load(open(os.path.join(d, 'backend.json'))).get('backend', d) if os.path.exists(os.path.join(d, 'backend.json')) else d
        cols.append((b, s['variants'].get('full', {}).get('holdout', {})))
    print('指标（holdout，full 变体）'.ljust(22) + ''.join(c[0][:22].ljust(24) for c in cols))
    for k in keys:
        print(k.ljust(22) + ''.join(str(c[1].get(k)).ljust(24) for c in cols))
    print('\n越高越好：tier_hit judge_sim chrf_top；越低越好：tier_logloss llm_lat_logloss；'
          'discrim_correct 越接近 0.5 越像真人；bias_* 越接近 0 越不讨好（正数 = 往好里猜）')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    f = sp.add_parser('fork'); f.add_argument('--src', required=True); f.add_argument('--dst', required=True)
    for n in ('predict', 'judge'):
        p = sp.add_parser(n)
        p.add_argument('--out', required=True)
        p.add_argument('--backend', default='claude' if n == 'predict' else None)
        p.add_argument('--model'); p.add_argument('--effort'); p.add_argument('--base-url')
        p.add_argument('--workers', type=int, default=4)
    c = sp.add_parser('compare'); c.add_argument('dirs', nargs='+')
    a = ap.parse_args()
    dict(fork=cmd_fork, predict=cmd_predict, judge=cmd_judge, compare=cmd_compare)[a.cmd](a)
