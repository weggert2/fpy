from pathlib import Path

import pytest

import fpy.error
from fpy.bytecode.assembler import deserialize_directives, serialize_directives
from fpy.compiler import (
    analysis_to_fpybc_directives,
    analyze_ast,
    compile_to_fpybin,
    fpybin_source_map,
    text_to_ast,
)
from fpy.state import CompileState, get_base_compile_state
from fpy.syntax import AstDef

DICT = str(Path(__file__).parent / "RefTopologyDictionary.json")
GOLDEN = Path(__file__).parent / "golden"


def _manual(source: str) -> tuple[bytes, int]:
    state = get_base_compile_state(DICT)
    body = text_to_ast(source)
    state = analyze_ast(body, state)
    directives, seq_arg_types = analysis_to_fpybc_directives(state)
    arg_specs = [(name, t.name, t.max_size) for name, t in seq_arg_types]
    return serialize_directives(
        directives, arg_specs, max_directive_size=state.max_directive_size
    )


def test_matches_manual_pipeline():
    source = (GOLDEN / "func_used.fpy").read_text()
    result = compile_to_fpybin(source, DICT)
    assert (result.data, result.crc) == _manual(source)


def test_deserialize_bytes():
    source = (GOLDEN / "func_used.fpy").read_text()
    result = compile_to_fpybin(source, DICT)
    assert isinstance(result.data, bytes) and len(result.data) > 0
    assert isinstance(result.crc, int)
    directives, _arg_type_names = deserialize_directives(result.data)
    assert len(directives) > 0


def test_compile_error_propagates():
    with pytest.raises(fpy.error.CompileError):
        compile_to_fpybin("not_a_real_callable(1)\n", DICT)


def test_node_meta_records_source_file(monkeypatch):
    monkeypatch.setattr(fpy.error, "file_name", "/some/driver.fpy")
    body = text_to_ast("x: U32 = 1\n")
    assert body.stmts[0].meta.file_name == "/some/driver.fpy"


def test_directives_record_originating_file(tmp_path, monkeypatch):
    """
    Functions get compiled into their calling sites, which may be in different files.
    Ensure that the file attribution remains correct.
    """
    driver = "driver.fpy"
    lib = str(tmp_path / "lib.fpy")
    Path(lib).write_text(
        "def bump(x: U64) -> U64:\n"
        "    y: U64 = x\n"
        "    y += 1\n"
        "    return y\n"
    )
    monkeypatch.setattr(fpy.error, "file_name", driver)
    state = get_base_compile_state(
        DICT,
        import_directories=[tmp_path],
        main_file_dir=tmp_path,
        main_file_path=driver,
    )
    body = text_to_ast("from lib import bump\n\nassert bump(1) == 2\n")
    state = analyze_ast(body, state)
    directives, _ = analysis_to_fpybc_directives(state)

    located = set()
    for d in directives:
        node = d.source_node
        if node is None:
            continue
        meta = getattr(node, "meta", node)
        if getattr(meta, "line", None) is None:
            continue
        located.add((getattr(meta, "file_name", None), meta.line))

    # Every emitting statement maps to exactly its own file and line: the driver's
    # import and assert to the driver, the def body (including the desugared
    # `y += 1`) to the library. The def signature (lib:1) and the blank driver
    # line emit no directives.
    assert located == {
        (driver, 1),  # from lib import bump
        (driver, 3),  # assert bump(1) == 2
        (lib, 2),  # y: U64 = x
        (lib, 3),  # y += 1  (desugared)
        (lib, 4),  # return y
    }


def test_source_map_locates_each_directive(tmp_path):
    """The source map has one entry per directive, each naming the file and
    line it came from, including lines in an imported file."""
    lib = tmp_path / "lib.fpy"
    lib.write_text(
        "\n".join(
            [
                "def bump(x: U64) -> U64:",
                "    y: U64 = x",
                "    y += 1",
                "    return y",
                "",
            ]
        )
    )
    driver = str(tmp_path / "driver.fpy")
    source = "from .lib import bump\n\nassert bump(1) == 2\n"

    result = compile_to_fpybin(
        source, DICT, main_file_dir=str(tmp_path), main_file_path=driver
    )

    source_map = result.source_map
    assert source_map["crc"] == result.crc
    directives, _ = deserialize_directives(result.data)
    assert len(source_map["directives"]) == len(directives)
    located = {
        (e["file"], e["line"]) for e in source_map["directives"] if e is not None
    }
    assert located == {
        (driver, 3),  # assert bump(1) == 2
        (str(lib.resolve()), 2),  # y: U64 = x
        (str(lib.resolve()), 3),  # y += 1
        (str(lib.resolve()), 4),  # return y
    }


def test_source_map_omits_block_directives(tmp_path):
    """Directives a block generates for itself, such as the main sequence's
    frame allocation and exit, have None entries rather than the block's first
    line, here a comment."""
    driver = str(tmp_path / "driver.fpy")
    source = "# a comment\nx: U32 = 1\nif x == 1:\n    CdhCore.cmdDisp.CMD_NO_OP()\n"

    result = compile_to_fpybin(
        source, DICT, main_file_dir=str(tmp_path), main_file_path=driver
    )

    entries = result.source_map["directives"]
    assert {e["line"] for e in entries if e is not None} == {2, 3, 4}
    assert None in entries


def test_source_map_entry_without_source_is_none():
    """A directive with no originating statement has a None entry."""

    class Bare:
        source_node = None

    assert fpybin_source_map(CompileState(), [Bare()], 7) == {
        "crc": 7,
        "statements": [],
        "directives": [None],
    }


def _analyze_for_map(source: str, path: str, monkeypatch, **state_args):
    """Compile source as if from the file at path, returning the analysis state
    and its source map."""
    monkeypatch.setattr(fpy.error, "file_name", path)
    state = get_base_compile_state(DICT, **state_args)
    state = analyze_ast(text_to_ast(source), state)
    directives, _ = analysis_to_fpybc_directives(state)
    return state, fpybin_source_map(state, directives, 0)


def _inside(inner, outer) -> bool:
    """Whether inner's source starts inside outer's."""
    start = (outer.meta.line, outer.meta.column)
    end = (outer.meta.end_line, outer.meta.end_column)
    position = (inner.meta.line, inner.meta.column)
    return inner.meta.file_name == outer.meta.file_name and start <= position < end


def _assert_statements_match_directives(state, source_map):
    """The statements in the fpybin are exactly the lines its directives map
    to: every statement outside an uncalled function makes a directive, and
    every directive maps to a statement."""
    uncalled = [
        stmt
        for stmt in state.source_stmts
        if isinstance(stmt, AstDef) and stmt not in state.used_funcs
    ]
    in_uncalled = {
        (stmt.meta.file_name, stmt.meta.line)
        for stmt in state.source_stmts
        if any(_inside(stmt, d) for d in uncalled)
    }
    statements = {(e["file"], e["line"]) for e in source_map["statements"]}
    located = {(e["file"], e["line"]) for e in source_map["directives"] if e}
    assert located == statements - in_uncalled


# Every kind of statement, including ones that make no directives, span more
# than one line, or are left out of the fpybin.
EVERY_STATEMENT = """\
# a comment
x: I64 = 1
y: I64 = (x +
          x)
def called(a: I64) -> I64:
    b: I64 = a + 1
    return b
def uncalled(a: I64) -> I64:
    return a * 2

if x == 2:
    pass
elif (x ==
      1):
    x = called(x)
else:
    x = 4
for i in 0 .. 3:
    if i == 0:
        continue
    pass
while y < 5:
    y += 1
    if y == 4:
        break
check y > 0 timeout Fw.TimeIntervalValue(1, 0) persist Fw.TimeIntervalValue(0, 0) period Fw.TimeIntervalValue(0, 100000):
    CdhCore.cmdDisp.CMD_NO_OP()
timeout:
    assert False, 1
5
assert x == 2
"""


def test_source_map_statements(monkeypatch):
    """`statements` lists the first line of each statement that is code,
    including those in uncalled functions, and leaves out comments, `pass`,
    `def`, `else:`, `timeout:`, constant expressions and continuation lines.
    Each directive maps to its statement's first line, including `elif`
    conditions and `break`/`continue` jumps."""
    path = "/seq/every.fpy"
    state, source_map = _analyze_for_map(EVERY_STATEMENT, path, monkeypatch)

    statements = {e["line"] for e in source_map["statements"] if e["file"] == path}
    assert statements == {
        2,
        3,
        6,
        7,
        9,
        11,
        13,
        15,
        17,
        18,
        19,
        20,
        22,
        23,
        24,
        25,
        26,
        27,
        29,
        31,
    }
    located = {e["line"] for e in source_map["directives"] if e}
    assert located == statements - {9}  # uncalled() isn't in the fpybin
    _assert_statements_match_directives(state, source_map)


@pytest.mark.parametrize(
    "golden", sorted(GOLDEN.glob("*.fpy")), ids=lambda path: path.stem
)
def test_source_map_statements_match_golden(golden, monkeypatch):
    state, source_map = _analyze_for_map(golden.read_text(), str(golden), monkeypatch)
    _assert_statements_match_directives(state, source_map)


def test_source_map_statements_in_imported_file(tmp_path, monkeypatch):
    """Statements in an imported file are listed, including those of the
    functions nothing calls, which the fpybin leaves out."""
    lib = tmp_path / "lib.fpy"
    lib.write_text(
        "def bump(x: U64) -> U64:\n"
        "    return x + 1\n"
        "def unused(x: U64) -> U64:\n"
        "    y: U64 = x\n"
        "    return y\n"
    )
    driver = str(tmp_path / "driver.fpy")
    state, source_map = _analyze_for_map(
        "from .lib import bump\nassert bump(1) == 2\n",
        driver,
        monkeypatch,
        main_file_dir=str(tmp_path),
        main_file_path=driver,
    )

    lib_path = str(lib.resolve())
    assert {(e["file"], e["line"]) for e in source_map["statements"]} == {
        (driver, 2),
        (lib_path, 2),
        (lib_path, 4),
        (lib_path, 5),
    }
    _assert_statements_match_directives(state, source_map)
