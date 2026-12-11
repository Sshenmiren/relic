"""exe 入口：等同于 python -m sandbox.server。"""
import sys
from sandbox.server import main

if __name__ == '__main__':
    sys.exit(main())
