"""Small, single-threaded spatial gate for a synthetic, alarm-free order.

Only the control loop supplies ticks and scan receipts. A worker returns an
empty-argument call. The example stops at the first pick, handoff or timeout.
No hardware, model, physical success check or asynchronous fallback runs here.
"""
from dataclasses import dataclass
import re
import sys

from posttrain import legal_tools


COMMAND = re.compile(
    r"(?:请)?(?:把|将)?(?:(?:带)?(?P<dot>白|黑)点(?:的)?红块(?P<code>[GR]|\([GR]\)|（[GR]）)?|(?P<short>[GR]))"
    r"(?:送到|送入|放入|放到|移到|→|->)移动料盘(?:里|中)?[。！!]?"
)
ZONES = ("free", "rail", "corner")


def parse_instruction(text):
    """Bind the instruction to one optical marker. No tool or pose is parsed."""
    if type(text) is not str or not 0 < len(text) <= 80:
        raise ValueError("请提供单行指令")
    match = COMMAND.fullmatch(re.sub(r"[ \t　]+", "", text))
    if not match:
        raise ValueError("请明确唯一目标和移动料盘，例如“把白点红块送到移动料盘”")
    if match["short"]:
        return match["short"]
    target = {"白": "G", "黑": "R"}[match["dot"]]
    if match["code"] and match["code"].strip("()（）") != target:
        raise ValueError("标记颜色与目标编号冲突")
    return target


@dataclass(frozen=True)
class Ticket:
    order_id: str
    target: str
    generation: int
    position_version: int
    start_tick: int
    deadline_tick: int
    legal: tuple[str, ...]

    def call(self, name):
        return dict(order_id=self.order_id, target=self.target, generation=self.generation,
                    position_version=self.position_version, name=name, arguments={})


class Gate:
    """The controller owns the location. A scan maps markers to geometric zones."""

    def __init__(self, order_id, instruction, zone=None):
        if type(order_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", order_id):
            raise ValueError("订单编号无效")
        if zone is not None and zone not in ZONES:
            raise ValueError("未知工位区域")
        self.order_id = order_id
        self.target = parse_instruction(instruction)
        self.zone = zone
        self.version = 1
        self.missing = False
        self.history = []
        self.tick = 0
        self.pending = self.inflight = None
        self.done = False

    def begin(self, window=1):
        if self.done or self.pending or self.inflight:
            raise ValueError("订单已结束或上次请求未完成")
        if type(window) is not int or not 1 <= window <= 4:
            raise ValueError("时限应为一至四拍")
        legal = legal_tools(history=self.history, verified=self.zone is not None, zone=self.zone,
                            alarm=False, tested=False, attempts=0, pushed="PUSH" in self.history,
                            missing=self.missing)
        self.pending = Ticket(self.order_id, self.target, len(self.history) + 1,
                              self.version, self.tick, self.tick + window, legal)
        return self.pending

    def issue(self, call, now):
        ticket = self.pending
        if ticket is None:
            raise ValueError("重复或未请求的调用")
        if type(now) is not int or now <= ticket.start_tick:
            raise ValueError("控制时钟错序")
        if now > ticket.deadline_tick:
            self.pending = None
            self.done = True
            raise ValueError("提案已过期，停止演示")
        if type(call) is not dict or set(call) != set(ticket.call("")):
            raise ValueError("调用字段不匹配")
        if call["order_id"] != ticket.order_id or call["target"] != ticket.target:
            raise ValueError("提案不属于此订单或目标")
        if type(call["generation"]) is not int or call["generation"] != ticket.generation:
            raise ValueError("决策序号已失效")
        if type(call["position_version"]) is not int or call["position_version"] != self.version:
            raise ValueError("位置版本已失效")
        if type(call["arguments"]) is not dict or call["arguments"]:
            raise ValueError("工具只接受空参数")
        name = call["name"]
        if type(name) is not str or name not in ticket.legal:
            raise ValueError("非法工具")
        self.pending = None
        self.inflight = ticket, name, now
        return name

    def finish(self, ticket, end, *, seen=None):
        if not self.inflight or ticket is not self.inflight[0]:
            raise ValueError("回执与调用不匹配")
        _, name, issued = self.inflight
        if type(end) is not int or end < issued:
            raise ValueError("回执时间错序")
        if name == "SCAN":
            if type(seen) is not dict or any(k not in ("R", "G") or v not in ZONES
                                             for k, v in seen.items()):
                raise ValueError("无效的扫描回执")
            self.zone = seen.get(self.target)
            self.missing = self.zone is None
            self.version += 1
        elif seen is not None:
            raise ValueError("仅扫描回执可刷新位置")
        elif name == "PUSH":
            self.zone = None
            self.version += 1
        else:
            self.done = True
        self.history.append(name)
        self.tick = end
        self.inflight = None


def demo(instruction):
    gate = Gate("demo", instruction, zone="corner")
    print(f"合成演示 · 目标 {gate.target}，无实际运动")
    first = gate.begin()
    gate.issue(first.call("PUSH"), 1)
    gate.finish(first, 8)
    scan = gate.begin()
    print(f"PUSH 后位置 v{gate.version} 失效，只允许 {' / '.join(scan.legal)}")
    gate.issue(scan.call("SCAN"), 9)
    gate.finish(scan, 12, seen={gate.target: "free"})
    pick = gate.begin()
    print(f"SCAN 后位置 v{gate.version} 已确认")
    stale = dict(pick.call("GRASP"), position_version=first.position_version)
    try:
        gate.issue(stale, 13)
    except ValueError as error:
        print(f"拦截旧位置抓取 · {error}")
    print("使用当前版本，允许下发", gate.issue(pick.call("GRASP"), 13))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("请提供一条指令")
    try:
        demo(sys.argv[1] if len(sys.argv) == 2 else "把白点红块送到移动料盘")
    except ValueError as error:
        sys.exit(str(error))
