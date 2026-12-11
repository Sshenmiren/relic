import os, sys, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backtest.latency import weighted_km, bucket_probs, INF
from backtest.packer import assert_point_in_time, LeakError
from backtest.kb import Claim, admissible
from backtest.items import bucket_of

def test_km_no_censor():
    atoms, tail = weighted_km([(1, True, 1), (2, True, 1), (3, True, 2)])
    assert abs(sum(m for _, m in atoms) + tail - 1) < 1e-9 and tail < 1e-9

def test_km_censor_moves_mass_to_tail():
    atoms, tail = weighted_km([(1, True, 1), (5, False, 1)])
    assert abs(tail - 0.5) < 1e-9

def test_bucket_probs_sum():
    p = bucket_probs([(30, .5), (5000, .3), (INF, .2)])
    assert abs(sum(p) - 1) < 1e-9 and p[0] > p[3] > p[1]

def test_buckets():
    assert bucket_of(60) == 0 and bucket_of(None) == 5 and bucket_of(90000) == 5

def test_leak_message_after_T():
    with pytest.raises(LeakError):
        assert_point_in_time({'T': 100, 'ts': [50, 101], 'claims': []})

def test_leak_claim_known_later():
    c = Claim('x', 'H', 'event', 't', 10, None, 200)
    with pytest.raises(LeakError):
        assert_point_in_time({'T': 100, 'ts': [], 'claims': [c]})

def test_user_recollection_without_chat_excluded():
    c = Claim('n', 'dyad', 'event', 't', 10, None, 20, source='user_recollection')
    assert not admissible(c, 100)
    c.provenance = ['msg1']
    assert admissible(c, 100)

def test_pending_hidden():
    assert not admissible(Claim('r', 'H', 'relationship', 't', 1, None, 1, status='pending'), 100)

def test_forbidden_string():
    with pytest.raises(LeakError):
        assert_point_in_time({'T': 1, 'ts': [], 'claims': []}, '这是RELIC回测', ['RELIC'])
