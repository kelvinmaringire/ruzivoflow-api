"""Give each node the assistant creates a place on the canvas. No AI.

The canvas draws every connection as a jsPlumb Bezier from the source's Right
anchor to the target's Left anchor, between 46px round nodes with their title
underneath. The layout follows how users arrange such a canvas themselves:

* a chain reads left to right in a zig-zag: each next node one column to the
  right and alternately half a row down or up, so each wire is a visible
  S-curve instead of a flat line hidden behind the titles;
* branches of one node fan out on both sides of it (first the side the
  zig-zag goes, then the other), further rows stacking outwards;
* a node fed by several sits right of the right-most, level with their middle,
  so the wires come in evenly from above and below;
* a new input that joins a branch (the test data of ``predict``, the second
  table of ``merge``) sits just left of the node it feeds, on the side away
  from that node's other input, so the two wires do not cross;
* any other new node that nothing feeds (a read node) goes below everything,
  in the left-most column;
* a node never goes left of a node that feeds it (the curve would loop back),
  above or left of the canvas margin, or onto another node.

Existing nodes never move.

    change = place_new_nodes(workflow, plan.to_change())
    change.edits[0].position  # Position(x=160.0, y=172.0)
"""
from collections import defaultdict
from itertools import count

from ..schemas import Position, ProposedChange, WorkflowSnapshot
from ..schemas.workflow import CreateNodeEdit

# The spacing of a hand-made canvas (workflow "Titanic"): ~120px per column,
# ~72px up or down per step.
COLUMN_GAP = 120
ZIGZAG = 72
# Between branches stacked on the same side of their node.
ROW_GAP = 100
# The first node of an empty canvas; leaves room above for an input that joins later.
ORIGIN = Position(x=40, y=100)
# Nodes are kept at least this far from the canvas's top and left edges.
MARGIN = 20
# Closer than this, two nodes overlap: a 46px icon with a title below it
# (10px text, centred, about 60-110px wide). A column is wider than MIN_DX, so
# neighbouring columns never collide whatever their heights.
MIN_DX = 115
MIN_DY = 70


def place_new_nodes(workflow: WorkflowSnapshot, change: ProposedChange) -> ProposedChange:
    """Fill in ``position`` on every create_node edit of ``change``, and return it."""
    pending = {edit.ref: edit for edit in change.edits if isinstance(edit, CreateNodeEdit)}
    if not pending:
        return change
    return _Layout(workflow, change, pending).run()


class _Layout:
    def __init__(self, workflow, change, pending):
        self.change = change
        self.pending = pending
        self.placed = {node.id: node.position for node in workflow.nodes if node.position}
        self.feeders = defaultdict(list)
        self.consumers = defaultdict(list)
        for edge in workflow.apply(change).edges:
            self.feeders[edge.target].append(edge.source)
            self.consumers[edge.source].append(edge.target)
        self.side_inputs = {ref for ref in pending if self._joins_a_branch(ref)}

    def run(self) -> ProposedChange:
        while self.pending:
            # A loop of new nodes can never be ready: take the first.
            ref = next((r for r in self.pending if self._ready(r)), next(iter(self.pending)))
            self.placed[ref] = self.pending.pop(ref).position = self._place(ref)
        return self.change

    # --- order ----------------------------------------------------------------

    def _new_root(self, ref) -> bool:
        return ref in self.pending and not self.feeders[ref]

    def _joins_a_branch(self, ref) -> bool:
        """A new node nothing feeds, feeding a node that also has a real input."""
        return not self.feeders[ref] and any(
            any(f != ref and not self._new_root(f) for f in self.feeders[c]) for c in self.consumers[ref]
        )

    def _ready(self, ref) -> bool:
        if ref in self.side_inputs:  # placed from the node it feeds
            return any(c in self.placed for c in self.consumers[ref])
        return not any(f in self.pending and f not in self.side_inputs for f in self.feeders[ref])

    # --- spots ----------------------------------------------------------------

    def _place(self, ref) -> Position:
        if ref in self.side_inputs and (spot := self._side_input_spot(ref)):
            return spot
        sources = [self.placed[f] for f in self.feeders[ref] if f in self.placed]
        if len(sources) == 1:
            parent_id = next(f for f in self.feeders[ref] if f in self.placed)
            parent = sources[0]
            step = self._zig(parent_id)
            return self._free(parent.x + COLUMN_GAP, parent.y + step * ZIGZAG, mirror=parent.y - step * ZIGZAG)
        if sources:
            return self._free(max(p.x for p in sources) + COLUMN_GAP, _mean_y(sources))
        if self.placed:
            taken = self.placed.values()
            return self._free(min(p.x for p in taken), max(p.y for p in taken) + ROW_GAP, outwards=1)
        return self._free(ORIGIN.x, ORIGIN.y)

    def _side_input_spot(self, ref) -> Position | None:
        """Left of the node it feeds; None when that node is too close to the left edge."""
        target_id = next((c for c in self.consumers[ref] if c in self.placed), None)
        if target_id is None or self.placed[target_id].x - COLUMN_GAP < MARGIN:
            return None
        target = self.placed[target_id]
        others = [self.placed[f] for f in self.feeders[target_id] if f != ref and f in self.placed]
        side = -1 if not others or _mean_y(others) >= target.y else 1  # away from the other input
        return self._free(target.x - COLUMN_GAP, target.y + side * ZIGZAG, mirror=target.y - side * ZIGZAG)

    def _zig(self, node_id) -> int:
        """+1 when the next node in the chain goes down from ``node_id``, -1 when up."""
        node = self.placed[node_id]
        parents = [self.placed[f] for f in self.feeders[node_id] if f in self.placed]
        return -1 if parents and node.y > _mean_y(parents) else 1

    def _free(self, x, y, *, mirror=None, outwards=None) -> Position:
        """The first free spot in column ``x``: ``y``, then ``mirror``, then rows further out.

        ``outwards`` (+1 down, -1 up) is the side ``y`` lies on; rows alternate
        between that side and the mirror's. Rows above the margin are skipped.
        """
        x = max(round(x), MARGIN)
        if outwards is None:
            outwards = 1 if mirror is None or y >= mirror else -1
        for y_ in self._candidate_rows(y, mirror, outwards):
            if y_ >= MARGIN and not self._taken(x, y_):
                return Position(x=x, y=y_)
        raise AssertionError("unreachable: rows below are always free")

    @staticmethod
    def _candidate_rows(y, mirror, outwards):
        y = round(y)
        if mirror is None:
            mirror = y  # rows then alternate around y
            yield y
        else:
            mirror = round(mirror)
            yield y
            yield mirror
        for k in count(1):
            yield y + outwards * k * ROW_GAP
            yield mirror - outwards * k * ROW_GAP

    def _taken(self, x, y) -> bool:
        return any(abs(x - p.x) < MIN_DX and abs(y - p.y) < MIN_DY for p in self.placed.values())


def _mean_y(points) -> float:
    return sum(p.y for p in points) / len(points)
