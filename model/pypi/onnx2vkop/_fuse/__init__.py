"""The fusion passes, split by what each needs to be true about the graph.

Each module is a mixin class; `FusionOptimizer` in optimizer.py derives
from all of them. That keeps `FusionOptimizer.match_attention` as the
one attribute path the tests and the registry already use.
"""
