"""Arms: (H) native multi-turn 200 + Opus psych model in hidden system note, reasoner thinks with it first;
(P) pack 200 + Opus model, analyst prompt. Scored with behavior judge on val."""
import sys, os, json
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, native, behavior
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
val = c.cfg['val']
model = open('/root/sealed/stage1/psych_model.md').read()
PERSONA = ('下面是一位心理学者根据你截止 2026-08-19 的聊天写的分析，文中的“她/H”就是你。\n'
           '回 P 之前，先在心里按这份分析过一遍：你此刻大概在干嘛、心情怎样、P 这几句激活了你哪种需要、防御或触发点，'
           '你真实会怎么做（秒回、晚回、敷衍、怼、岔开、认真长回都有可能）。想清楚以后，只输出你要发出去的消息本身。\n\n' + model)
arm = sys.argv[1]
if arm == 'H':
    os.environ['NATIVE_MODEL'] = 'deepseek-reasoner'
    native.run_arm(c, 'hy_val_native200_opus', val, 200, lambda k: PERSONA)
    print('H', dict(native.USAGE))
