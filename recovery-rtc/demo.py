"""Real worker thread, synthetic observations. No motors or model required."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from rtc import Scheduled, PERIOD


def slow(_):
    time.sleep(.6)
    return 'STOP', 600., {}


def demo():
    p = np.array([.01,.1,.99,1.,0,0,0,.04,-.04])
    pin = np.array([.23,.1,.95])
    part = np.array([.05,.1,.83,0.])
    with ThreadPoolExecutor(1) as worker:
        controller = Scheduled(p,pin,slow,pool=worker)
        controller.switch('locate')
        stamps = []
        for _ in range(16):
            if stamps:
                time.sleep(max(0,stamps[-1]+PERIOD-time.monotonic()))
            command = controller.step(p,part)
            assert np.isfinite(command).all()
            stamps.append(time.monotonic())
        controller.finish()
    for e in controller.events:
        print(e)
    assert [e['tool'] for e in controller.events if e['event']=='dispatch'] == ['GRAB']
    print(f"commands {len(stamps)}, longest gap {1000*max(np.diff(stamps)):.2f} ms")


if __name__ == '__main__':
    demo()
