"""回测框架入口（带上 vendor 路径）：python bt.py prepare ... 等同于 python -m backtest.run prepare ..."""
import os, runpy, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendor'))
runpy.run_module('backtest.run', run_name='__main__')
