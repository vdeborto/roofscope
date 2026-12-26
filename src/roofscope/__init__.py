"""roofscope: roofline-based time accounting of LLM inference.

Every millisecond of a production decoding step is booked either to a model component, against
that component's roofline, or to a named overhead (time outside the model, idle time). Start with
the README, then `core/accounting.py`, which defines every reported quantity.
"""

__version__ = "0.2.0.dev0"
