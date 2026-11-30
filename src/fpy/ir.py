from __future__ import annotations
from dataclasses import dataclass, field
from fpy.syntax import Ast


class Ir:
    pass


class IrLabel(Ir):
    def __init__(self, node: Ast, label: str):
        super().__init__()
        self.name = f"{node.id}.{label}"

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, value):
        return isinstance(value, IrLabel) and value.name == self.name

    def __repr__(self):
        return f"IrLabel({self.name})"


def _source_node_field():
    """The AST node whose emission produced this Ir, stamped by
    EmitterWithNodeInfo.emit and carried onto the directive ResolveLabels makes
    from it. Not part of equality or hashing."""
    return field(default=None, compare=False, hash=False, repr=False)


@dataclass(frozen=True, unsafe_hash=True)
class IrGoto(Ir):
    label: IrLabel
    source_node: Ast | None = _source_node_field()


@dataclass(frozen=True, unsafe_hash=True)
class IrIf(Ir):
    goto_if_false_label: IrLabel
    source_node: Ast | None = _source_node_field()


@dataclass(frozen=True, unsafe_hash=True)
class IrPushLabelOffset(Ir):
    """pushes the label's offset from the start of the file to the stack, as a StackSizeType"""

    label: IrLabel
    source_node: Ast | None = _source_node_field()
