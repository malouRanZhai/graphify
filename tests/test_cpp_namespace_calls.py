"""C++ namespace free functions and qualified/chained member-call resolution.

Mirrors tests/test_cpp_objc_cross_file_calls.py. Three gaps found on a real
C++ inference-runtime corpus:

  1. A free function DEFINED inside `namespace ns { ... }` (multi-line
     signature, pointer/reference params) must produce a node, stamped with
     `metadata.cpp_namespace` so callers can bind to it.
  2. A qualified call `ns::fn(...)` — the scope names a NAMESPACE, not a class —
     produced zero edges: the old resolver only tried the type index (and only
     for a capitalized scope). It must resolve to the one function defined in
     that namespace -> EXTRACTED.
  3. A CHAINED-receiver member call (`ctx.kv->method()`) produced zero edges:
     the local var table can't type a chain. It may fall back to a
     corpus-UNIQUE member-name match -> INFERRED, guarded by the god-node rule
     and a std-member-name denylist. A BARE unknown identifier receiver still
     never resolves (the #1547 precision rule is pinned by
     test_cpp_unknown_receiver_emits_no_edge).
"""
from __future__ import annotations

from pathlib import Path

from graphify.extract import extract


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _label(result: dict, nid: str) -> str:
    for n in result["nodes"]:
        if n["id"] == nid:
            return n.get("label", "")
    return f"<{nid}>"


def _call_edges(result: dict, relations=("calls",)):
    """{(source_label, relation, target_label, confidence)} for the given relations."""
    out = set()
    for e in result["edges"]:
        if e.get("relation") in relations:
            out.add((
                _label(result, e["source"]),
                e["relation"],
                _label(result, e["target"]),
                e.get("confidence"),
            ))
    return out


# ── namespace free-function nodes ─────────────────────────────────────────────

def test_cpp_namespace_free_function_gets_node_with_namespace_stamp(tmp_path: Path):
    # A multi-line-signature free function inside `namespace attention` gets a
    # node (same id shape as a top-level free function — decl/def merging is
    # unchanged) stamped with metadata.cpp_namespace for the call resolver.
    src = _write(tmp_path / "attention.cpp", (
        "namespace attention {\n"
        "\n"
        "void compute(const float* q,\n"
        "             const KVCacheManager& kv_cache,\n"
        "             int layer_idx,\n"
        "             float* output_buffer,\n"
        "             int seq_len, float scale) {\n"
        "    (void)q;\n"
        "}\n"
        "\n"
        "struct MixerWeights { int a; };\n"
        "\n"
        "}  // namespace attention\n"
    ))
    result = extract([src], cache_root=tmp_path / "cache")

    funcs = [n for n in result["nodes"] if n.get("label") == "compute()"]
    assert len(funcs) == 1, [n["id"] for n in result["nodes"]]
    assert (funcs[0].get("metadata") or {}).get("cpp_namespace") == "attention"
    # The struct in the same namespace keeps its node too.
    assert any(n.get("label") == "MixerWeights" for n in result["nodes"])


def test_cpp_anonymous_and_nested_namespace_functions_get_nodes(tmp_path: Path):
    # `namespace {}` (no name) must not crash or eat definitions; nested
    # `namespace a::b {}` stamps the full path.
    src = _write(tmp_path / "mixer.cpp", (
        "namespace ssm {\n"
        "namespace {\n"
        "float silu(float x) { return x; }\n"
        "}\n"
        "void mixer_step(float* h) { (void)h; }\n"
        "}\n"
        "namespace a::b {\n"
        "void deep_fn() {}\n"
        "}\n"
    ))
    result = extract([src], cache_root=tmp_path / "cache")

    meta = {n["label"]: (n.get("metadata") or {}).get("cpp_namespace")
            for n in result["nodes"] if n.get("label", "").endswith("()")}
    assert meta.get("mixer_step()") == "ssm"
    assert meta.get("silu()") == "ssm"       # anonymous segment adds nothing
    assert meta.get("deep_fn()") == "a::b"


# ── qualified `ns::fn()` calls (EXTRACTED) ────────────────────────────────────

def test_cpp_namespace_qualified_call_resolves_extracted(tmp_path: Path):
    # decode.cpp calls `attention::compute(...)` (multi-line, like the real
    # corpus). The scope is a lowercase NAMESPACE — the old type-index-only
    # path dropped it. Resolves cross-file to the one namespace function.
    base = tmp_path / "src"
    _write(base / "attention.cpp", (
        "namespace attention {\n"
        "void compute(const float* q, int n) { (void)q; (void)n; }\n"
        "}\n"
    ))
    _write(base / "decode.cpp", (
        "void forward_token(const float* q) {\n"
        "    attention::compute(q,\n"
        "                       4);\n"
        "}\n"
    ))
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert ("forward_token()", "calls", "compute()", "EXTRACTED") in calls


def test_cpp_namespace_tail_qualified_call_resolves(tmp_path: Path):
    # A call qualified by the namespace TAIL (`b::deep_fn()` from a sibling of
    # `namespace a::b`) binds via the tail-segment index key.
    base = tmp_path / "src"
    _write(base / "deep.cpp", "namespace a::b {\nvoid deep_fn() {}\n}\n")
    _write(base / "use.cpp", "void go() { b::deep_fn(); }\n")
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert ("go()", "calls", "deep_fn()", "EXTRACTED") in calls


def test_cpp_namespace_qualified_call_godnode_guard(tmp_path: Path):
    # The SAME namespace name in two files each defining helper(): two
    # candidates -> ZERO edges (no fan-out, no arbitrary pick).
    base = tmp_path / "src"
    _write(base / "u1.cpp", "namespace util {\nvoid helper() {}\n}\n")
    _write(base / "u2.cpp", "namespace util {\nvoid helper() {}\n}\n")
    _write(base / "use.cpp", "void go() { util::helper(); }\n")
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert not any(c[0] == "go()" and c[2] == "helper()" for c in calls)


def test_cpp_class_qualified_call_still_wins_over_namespace(tmp_path: Path):
    # `Foo::bar()` where Foo is a CLASS keeps the pre-existing type-index
    # resolution (EXTRACTED, target under the class) — the namespace tier only
    # runs when the type lookup misses.
    base = tmp_path / "src"
    _write(base / "Foo.h", "class Foo {\npublic:\n  static void bar();\n};\n")
    _write(base / "Foo.cpp", '#include "Foo.h"\nvoid Foo::bar() {}\n')
    _write(base / "Main.cpp", '#include "Foo.h"\nint main() { Foo::bar(); }\n')
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert ("main()", "calls", "bar", "EXTRACTED") in calls


# ── parameter-typed receivers (INFERRED) ──────────────────────────────────────

def test_cpp_parameter_receiver_member_call_resolves(tmp_path: Path):
    # `void go(Foo& f) { f.bar(); }` — the receiver is a PARAMETER, previously
    # invisible to the local var table (block declarations only).
    base = tmp_path / "src"
    _write(base / "Foo.h", "class Foo {\npublic:\n  void bar();\n};\n")
    _write(base / "Foo.cpp", '#include "Foo.h"\nvoid Foo::bar() {}\n')
    _write(base / "Main.cpp", '#include "Foo.h"\nvoid go(Foo& f) { f.bar(); }\n')
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert ("go()", "calls", "bar", "INFERRED") in calls


def test_cpp_pointer_parameter_receiver_resolves(tmp_path: Path):
    base = tmp_path / "src"
    _write(base / "Foo.h", "class Foo {\npublic:\n  void bar();\n};\n")
    _write(base / "Foo.cpp", '#include "Foo.h"\nvoid Foo::bar() {}\n')
    _write(base / "Main.cpp", '#include "Foo.h"\nvoid go(Foo* f) { f->bar(); }\n')
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert ("go()", "calls", "bar", "INFERRED") in calls


# ── chained-receiver fallback (INFERRED, guarded) ─────────────────────────────

def test_cpp_chained_receiver_unique_member_falls_back_inferred(tmp_path: Path):
    # `c.kv->tick()` — the chain can't be table-typed; `tick` is defined on
    # exactly ONE type in the corpus, so the unique-name fallback emits one
    # INFERRED edge.
    base = tmp_path / "src"
    _write(base / "KV.h", "class KV {\npublic:\n  void tick();\n};\n")
    _write(base / "KV.cpp", '#include "KV.h"\nvoid KV::tick() {}\n')
    _write(base / "Ctx.h", '#include "KV.h"\nstruct Ctx { KV* kv; };\n')
    _write(base / "Main.cpp",
           '#include "Ctx.h"\nvoid step(Ctx& c) { c.kv->tick(); }\n')
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert ("step()", "calls", "tick", "INFERRED") in calls


def test_cpp_chained_receiver_ambiguous_member_no_edge(tmp_path: Path):
    # Two types define tick(): the chained fallback bails (god-node guard).
    base = tmp_path / "src"
    _write(base / "A.h", "class A {\npublic:\n  void tick();\n};\n")
    _write(base / "B.h", "class B {\npublic:\n  void tick();\n};\n")
    _write(base / "Main.cpp",
           '#include "A.h"\n#include "B.h"\n'
           "struct Ctx { A* a; };\nvoid step(Ctx& c) { c.a->tick(); }\n")
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert not any(c[2] == "tick" for c in calls)


def test_cpp_chained_receiver_std_member_name_no_edge(tmp_path: Path):
    # `c.buf->size()` must NOT bind to a repo class that happens to define the
    # only size() — ubiquitous std member names are denylisted for the fallback.
    base = tmp_path / "src"
    _write(base / "Pool.h", "class Pool {\npublic:\n  int size();\n};\n")
    _write(base / "Main.cpp",
           "struct Ctx { void* buf; };\n"
           "void step(Ctx& c) { c.buf->size(); }\n")
    result = extract(sorted(base.glob("*")), cache_root=tmp_path / "cache")

    calls = _call_edges(result)
    assert not any(c[2] == "size" for c in calls)
