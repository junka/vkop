"""One switch turns on every pass's miss diagnostics.

`OptimizationStats.patterns_fused` says what fused and how much. The other half
of the question -- why did this pass not match my graph -- used to be answered
by a per-pass env var with its own prefix (VKOP_RMSNORM_DEBUG,
VKOP_SWIGLU_DEBUG). A new pass that had something to say meant a new variable
to remember and a new prefix to grep.

`fuse_shared.fuse_trace_on` / `fuse_trace` are that one switch. These tests pin
the contract that matters: on by default off, selectable globally or by pass,
the old per-pass variables still work (recipes and specs are written against
them), and every traced pass prints under one prefix so a single grep finds the
whole picture.
"""
import os

import pytest

from onnx2vkop._fuse.fuse_shared import fuse_trace, fuse_trace_on

TRACED = ["fuse_rms_norm", "fuse_swiglu_gate_up"]
ALIASED = {"fuse_rms_norm": "VKOP_RMSNORM_DEBUG",
           "fuse_swiglu_gate_up": "VKOP_SWIGLU_DEBUG"}

_ENV = ["VKOP_FUSE_TRACE", "VKOP_RMSNORM_DEBUG", "VKOP_SWIGLU_DEBUG"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


def test_off_by_default():
    assert not any(fuse_trace_on(p) for p in TRACED)


@pytest.mark.parametrize("value", ["1", "all", "*"])
def test_global_switch_covers_every_pass(monkeypatch, value):
    monkeypatch.setenv("VKOP_FUSE_TRACE", value)
    assert all(fuse_trace_on(p) for p in TRACED)


def test_named_list_selects_individual_passes(monkeypatch):
    monkeypatch.setenv("VKOP_FUSE_TRACE", "fuse_rms_norm")
    assert fuse_trace_on("fuse_rms_norm")
    assert not fuse_trace_on("fuse_swiglu_gate_up")


def test_named_list_tolerates_spaces(monkeypatch):
    monkeypatch.setenv("VKOP_FUSE_TRACE", " fuse_swiglu_gate_up , ")
    assert fuse_trace_on("fuse_swiglu_gate_up")
    assert not fuse_trace_on("fuse_rms_norm")


@pytest.mark.parametrize("pass_name,env", sorted(ALIASED.items()))
def test_legacy_per_pass_variable_still_works(monkeypatch, pass_name, env):
    """The old variables are still honoured, and only for their own pass --
    a recipe that set one never expected the other pass to start printing."""
    monkeypatch.setenv(env, "1")
    assert fuse_trace_on(pass_name)
    others = [p for p in TRACED if p != pass_name]
    assert not any(fuse_trace_on(p) for p in others)


def test_unknown_pass_name_is_simply_off(monkeypatch):
    monkeypatch.setenv("VKOP_FUSE_TRACE", "fuse_rms_norm")
    assert not fuse_trace_on("fuse_no_such_pass")


def test_read_per_call_not_cached(monkeypatch):
    """Tests and ad-hoc conversions flip the variable mid-process; caching it
    at import time would make that silently do nothing."""
    assert not fuse_trace_on("fuse_rms_norm")
    monkeypatch.setenv("VKOP_FUSE_TRACE", "1")
    assert fuse_trace_on("fuse_rms_norm")


def test_every_pass_prints_under_one_prefix(capsys):
    fuse_trace("fuse_rms_norm", "missed: {'pow is None': 3}")
    out = capsys.readouterr().out
    assert out.startswith("[fuse-trace:fuse_rms_norm] ")
    assert "missed: {'pow is None': 3}" in out
