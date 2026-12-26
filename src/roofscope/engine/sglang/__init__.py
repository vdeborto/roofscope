"""The SGLang engine (SGLang 0.5.23): the same measurements and output files as the vLLM engine.

- `runner`: builds SGLang's `ModelRunner` in-process and steps it one forward pass at a time;
- `walk`: labels of the modules for the eager reference run, from SGLang's layer classes;
- `routing`: the in-graph expert histogram, installed as SGLang's routed-experts capturer;
- `bench`: the measurement loop (`run`), which writes what `roofscope.analyze` reads.

The differences from a served SGLang engine are listed in `runner`.
"""
