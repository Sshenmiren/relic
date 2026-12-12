# PyInstaller 配置：python -m PyInstaller relic_sandbox.spec
# 产物是一个文件夹 dist/RELIC-Sandbox/，exe 旁边放 data/ 和 keys.env
import os
root = os.path.abspath('.')
a = Analysis(['launch.py'], pathex=[root, os.path.join(root, 'vendor'), os.path.join(root, 'vendor', 'm0scripts')],
             datas=[('sandbox/web', 'sandbox/web')],
             hiddenimports=['backtest', 'backtest.packer', 'backtest.kb', 'backtest.latency', 'backtest.items',
                            'backtest.prompts', 'backtest.data', 'backtest.backends', 'backtest.ds_backend',
                            'timeline', 'tzdata', 'anthropic', 'openai'],
             collect_all=[])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='RELIC-Sandbox', console=True)
coll = COLLECT(exe, a.binaries, a.datas, name='RELIC-Sandbox')
