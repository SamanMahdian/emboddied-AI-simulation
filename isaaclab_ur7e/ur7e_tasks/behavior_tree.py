"""A small behavior tree. It only decides what comes next, every movement is done by a trained policy.

Each tick returns RUNNING, SUCCESS or FAILURE:
  Sequence  one child after the other, fails as soon as one fails
  Retry     starts its child again when it fails, up to n times
"""
RUNNING, SUCCESS, FAILURE = "running", "success", "failure"


class Node:
    def __init__(self, name):
        self.name = name

    def start(self):
        """Called before the first tick, and again when the node is repeated."""

    def tick(self):
        raise NotImplementedError


class Sequence(Node):
    def __init__(self, name, *children):
        super().__init__(name)
        self.children = children

    def start(self):
        self.i = 0
        self.children[0].start()

    def tick(self):
        result = self.children[self.i].tick()
        if result != SUCCESS:
            return result
        self.i += 1
        if self.i == len(self.children):
            return SUCCESS
        self.children[self.i].start()
        return RUNNING


class Retry(Node):
    def __init__(self, times, child):
        super().__init__(child.name)
        self.times, self.child = times, child

    def start(self):
        self.failed = 0
        self.child.start()

    def tick(self):
        result = self.child.tick()
        if result != FAILURE:
            return result
        self.failed += 1
        if self.failed >= self.times:
            return FAILURE
        self.child.start()
        return RUNNING
