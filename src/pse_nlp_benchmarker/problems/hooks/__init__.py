"""Python hooks for setup that problem configs can't express in JSON.

Refer to them from a config as ``"pse_nlp_benchmarker.problems.hooks.<module>:<function>"``.
Each hook takes the model as its first argument, plus optional keyword arguments.
"""
