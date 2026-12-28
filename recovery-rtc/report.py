"""Validate the anonymous totals and recompute rates with Python 3."""
from pathlib import Path
import json


def report(data):
    assert data['clean_success'] + data['physical_drop'] == data['scenarios']
    for group, expected, size in [('matrix',12,24),('wall',4,4),('aligned',6,8)]:
        print(group)
        rows = data[group]
        assert len({(r['mode'],r['floor']) for r in rows}) == len(rows) == expected
        for r in rows:
            n, success, events = r['n'], r['rescued'], r['events']
            assert n == size
            assert success == sum(r['by_case'].values()) == n - sum(r['failures'].values())
            assert events['issue'] == sum(events[k] for k in ('timeout','stale','model','terminal'))
            assert events['dispatch'] == events['timeout'] + events['model']
            assert r['expired_prefix'] + r['revoked_suffix'] == 4*n
            if r['mode'] != 'rtc':
                assert events['timeout'] == 0
            if r['mode'] == 'rtc' and r['floor'] > data['timeout_ms']:
                assert events['model'] == 0
            wait = events['wait'] / data['control_hz'] / n
            msg = (f"{r['floor']:4} ms {r['mode']:6} {success:2}/{n} ({success/n:.1%}) "
                   f"mean hold {wait:.3f} s, model {events['model']}, fallback {events['timeout']}")
            if group == 'wall':
                msg += (f", {r['actual_hz']:.2f} Hz, P95 {r['dispatch_ms']['p95']:.2f} ms, "
                        f"over 75 ms {r['over75']}/{r['dispatch_ms']['n']}")
            print(msg)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    report(json.loads(Path(__file__).with_name('evidence.json').read_text()))
