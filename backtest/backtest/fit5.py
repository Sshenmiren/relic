"""v5: context-length ablation + corrected writing guide. Same cut points/val/test as the fit4 state.
Arms on val (90 x 3): static v3 portrait with recent chat 40 / 200 / previous+current day (cap 1200 msgs),
weekly portraits with guide g2 (my two bad "short/flat" items removed, her stance distribution as-of W added) at
40 and at the best context. Retrieval on in all arms. Winner vs static-40 on test once."""
import json, os, re, sys, collections, datetime as dt, zoneinfo
from . import fit2, fit3, fit4, packer, prompts
from .fit2 import P, jload, jsave, log, paired_gain, objective

DAYCAP = 1200
FORB = [f for f in fit2.FORBIDDEN if f != '讨好']   # '讨好' is an ordinary word that shows up in long chat windows
TZ = zoneinfo.ZoneInfo('Asia/Hong_Kong')

GUIDE2 = [
    fit4.GUIDE0[0],   # language mix from stats (kept: it worked)
    '写清楚触发长回复的具体情境：被问到在意的事、要解释误会/计划/时间线、或对方认真追问时，你会交代原因和细节；日常确认才缩成几个字。别把长回复只归给少数爱好话题。',
    '写清楚你被夸、被表白或被逗时反应不固定：被夸可能接受并解释，被表白会先质疑、慌乱、用问号或哭脸，被逗会配合玩梗或反叫昵称；别把固定损人短句写成默认反应。',
    '情绪和投入度按“脚本统计”里你回复态度的实际分布写；不要把你写成常常嫌烦、不耐烦的人，除非分布里冷淡/回避真的占多数。',
]


def recent_n_for(ctx, it, mode):
    if mode == 'day':
        d0 = dt.datetime.fromtimestamp(it.T, TZ).replace(hour=0, minute=0, second=0, microsecond=0) - dt.timedelta(days=1)
        n = sum(1 for m in packer.history(ctx.d, it.T) if m.kind != 'system' and m.ts >= d0.timestamp())
        return max(40, min(DAYCAP, n))
    return int(mode)


class Ctx5(fit4.Ctx4):
    def stance_dist(self, W):
        lab = {k: v for k, v in self.labels.items() if k in self.ans and (self.ans[k]['reply_ts'] or 9e18) < W}
        c = collections.Counter(lab.values())
        n = sum(c.values())
        if n < 20:
            return ''
        names = {'warm': '热情投入', 'accept': '正常接话', 'alt': '反问/讨价还价', 'deflect': '回避/敷衍', 'cold': '冷淡/不耐烦', 'none': '没回'}
        return f'- 已标注的 {n} 次回复里态度分布：' + '，'.join(f'{names[t]} {c[t] / n:.0%}' for t in names if c[t])

    def build_prompt(self, W, guide, with_sr):
        p = super().build_prompt(W, guide, with_sr)
        sd = self.stance_dist(W)
        return p.replace('\n\n=== 已核实的事实', ('\n' + sd if sd else '') + '\n\n=== 已核实的事实', 1)

    def _jobs(self, tag, ids, persona_for, mode, ns):
        jobs = {}
        for k in ids:
            it = self.items[k]
            pt = persona_for(k)
            text, meta = packer.build(self.d, self.kb, it, 'full', rules=[], recent_n=recent_n_for(self, it, mode))
            packer.assert_point_in_time(meta, text, FORB)
            pr = fit3.ROLEPLAY.format(persona=pt, tier_def=prompts.TIER_DEF, packet=fit3.to_second_person(text))
            for j in range(ns):
                jobs[f'pred__{tag}__s{j}__{k}'] = pr
        return jobs

    def eval_arm(self, tag, ids, persona_for, mode, ns=3):
        res = self._cached(self._jobs(tag, ids, persona_for, mode, ns), 'predictor')
        preds = {}
        for jid, txt in sorted(res.items()):
            k = jid.split('__')[-1]
            try:
                v = json.loads(re.search(r'\{.*\}', txt, re.S).group(0))
            except Exception:
                v = None
            preds.setdefault(k, []).append(v)
        judged, _ = self.judge(tag, preds)
        return self.item_scores(preds, judged)


def main(state):
    class A: pass
    a = A(); a.state = state; a.db = '../relic_backtest.db'; a.config = 'config'
    a.backend = os.environ.get('BACKEND', 'py:backtest.ds_backend:call'); a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
    c = Ctx5(a)
    val, test = c.cfg['val'], c.cfg['test']
    v3 = jload(P(state, 'persona_v3static.json'))
    static = lambda k: v3['text']
    out = jload(P(state, 'v5.json'), {})
    rows = {}
    # A: reuse fit4's static-40 val run (same packets, same tag)
    rows['static_40'], _ = fit3.run_eval(c, 'val_static_v3', val, v3)
    for mode in ('200', 'day'):
        rows[f'static_{mode}'] = c.eval_arm(f'v5_val_static_{mode}', val, static, mode)
    g2v = 2
    weeks = {k: c.week_of(c.items[k].T) for k in val + test}
    pt = c.portraits(list(weeks.values()), g2v, GUIDE2)
    weekly = lambda k: pt[int(weeks[k])]
    rows['weekly2_40'] = c.eval_arm('v5_val_weekly2_40', val, weekly, '40')
    ctx_arms = ['static_40', 'static_200', 'static_day']
    best_mode = max(['40', '200', 'day'], key=lambda m: objective(rows[f'static_{m}']))
    if best_mode != '40':
        rows[f'weekly2_{best_mode}'] = c.eval_arm(f'v5_val_weekly2_{best_mode}', val, weekly, best_mode)
    rep = {k: dict(fit4.summ(c, r), clean=fit4.summ(c, r, False), interrupted=fit4.summ(c, r, True)) for k, r in rows.items()}
    for x, y in [('static_200', 'static_40'), ('static_day', 'static_40'), ('static_day', 'static_200'),
                 ('weekly2_40', 'static_40')] + ([(f'weekly2_{best_mode}', f'static_{best_mode}')] if best_mode != '40' else []):
        g, pw, n = paired_gain(rows[y], rows[x]); rep[f'{x}_vs_{y}'] = dict(gain=g, p_improve=pw, n=n)
    # pick the overall winner on val, run it once on test against static-40
    win = max(rows, key=lambda k: objective(rows[k]))
    rep['val_winner'] = win
    trows = {'static_40': c.eval_arm('v5_test_static_40', test, static, '40')}
    if win != 'static_40':
        kind, mode = win.split('_')
        trows[win] = c.eval_arm(f'v5_test_{win}', test, static if kind == 'static' else weekly, mode)
        g, pw, n = paired_gain(trows['static_40'], trows[win]); rep['test_winner_vs_static_40'] = dict(gain=g, p_improve=pw, n=n)
    rep['test'] = {k: dict(fit4.summ(c, r), clean=fit4.summ(c, r, False), interrupted=fit4.summ(c, r, True)) for k, r in trows.items()}
    rep['guide2'] = GUIDE2
    jsave(P(state, 'v5.json'), rep)
    from . import ds_backend
    print(json.dumps(rep, ensure_ascii=False, indent=1)); print('USAGE', ds_backend.USAGE)


if __name__ == '__main__':
    main(sys.argv[1])
