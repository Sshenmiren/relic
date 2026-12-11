"""不需要私有数据的冒烟测试：模块能导入、默认路径对、网页文件在。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_imports_and_paths():
    from sandbox import engine, backends, server
    assert os.path.basename(engine.DATA) == 'data' or os.environ.get('RELIC_DATA')
    assert 'deepseek' in backends.DEFAULTS and 'claude' in backends.DEFAULTS
    assert os.path.exists(os.path.join(server.WEB, 'index.html'))


def test_config_templates_parse():
    import json
    d = os.path.join(ROOT, 'data', 'config.example')
    for f in ('people.json', 'narratives.json', 'third_parties.json', 'thread_labels.json'):
        json.load(open(os.path.join(d, f), encoding='utf-8'))
