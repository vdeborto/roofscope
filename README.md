<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roofscope-dark.svg">
    <img src="assets/roofscope-light.svg" width="112" alt="roofscope: a lens over the ridge point of a roofline, with measured kernels below the roof">
  </picture>
</p>
<h1 align="center">roofscope</h1>
<p align="center">Roofline-based time accounting of LLM inference.<br>
The measurement library of <a href="https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/"><b>Decoding at the Ridge</b></a>.</p>

A kernel with $F$ FLOPs and $Q$ bytes of memory traffic cannot finish faster than
$\max(F/\pi, Q/\beta)$, with $\pi$ the compute rate and $\beta$ the memory bandwidth of the GPU. A
served model runs slower than the sum of these rooflines. roofscope measures by how much, and why.

For a decoder at batch $B$ and context $C$, it times a production decoding step, with CUDA graphs on,
and books every millisecond either to a component of the model (experts, dense GEMMs, window and
global attention, vocabulary head) or to an overhead (kernels outside the model, idle time). For
each component $c$ the report gives its time $t_c$, its roofline $\tau_c$ at the expert routing of
the run, its efficiency $\eta_c = \tau_c / t_c$, and the time a better kernel could recover.

## Install

```bash
git clone https://github.com/vdeborto/roofscope && cd roofscope
pip install -e ".[modal]"    # measure on Modal
pip install -e ".[vllm]"     # or on this machine's GPU, with vLLM 0.28
```

The cost model, the analysis and the report run without a GPU.

## Use

An evaluation is one YAML file: the model, the decoder (`ar`, autoregressive, or `td`, block text
diffusion), the prompts, the grid of points, the precision and the GPU.

```bash
CONFIG=examples/book/td_lo.yaml
CEILINGS=examples/ceilings/h200_burst.json

# the roofline and the memory of one point, without a GPU
roofscope predict $CONFIG --batch 8 --context 4096 --ceilings $CEILINGS

# measure the grid on Modal (--backend local: on this machine), then copy the runs to runs/
roofscope run $CONFIG
modal run src/roofscope/backends/modal_app.py::fetch --name book-td-lo

# label the kernels, then write report.md and report.json
roofscope analyze runs/book-td-lo
roofscope report runs/book-td-lo --config $CONFIG --ceilings $CEILINGS

# the longest kernels of one component
roofscope kernels runs/book-td-lo --batch 8 --context 4096 --component experts
```

`python -m roofscope.config` prints every field of a config. The other entry points of
`src/roofscope/backends/modal_app.py` measure a GPU's ceilings, read a model's structure from the
engine, test the plugins and count DRAM bytes with Nsight Compute.

## Reproduce the book

`examples/book` holds the six configs behind the book's measurements: Gemma 4 26B-A4B (`ar`),
DiffusionGemma with vLLM's kernels (`tdstock`) and DiffusionGemma with the book's two kernels
(`td`), each at contexts 1k and 4k (`lo`) and 16k and 64k (`hi`), with six repeats per point on an
H200. Run, analyse and report each one as above; the measured gain of TD over AR is then

```bash
roofscope compare runs/book-td-lo/report.json runs/book-ar-lo/report.json
```

The report compares each component with the ceilings you pass and the expert counts of the run. The
book's *complete roofline* also counts kernel launches and activations, and uses a fitted routing law;
roofscope does not compute it, so the efficiencies of the report differ from those of the book's
chapter on optimised kernels.

`examples/ceilings` holds the measured rates of the H200 (`burst` for kernels of a few
milliseconds, `sustained` at the power cap), the H100 and the B200.

## Layout

```
src/roofscope/
  core/       cost model, trace parsing, kernel labelling, accounting, report
  engine/     the measurement loops for vLLM 0.28 and SGLang 0.5.23
  measure/    GPU ceilings, Nsight Compute
  plugins/    the book's engine fixes and kernels for DiffusionGemma
  backends/   Modal
  data/       prompts of exact token length from PG-19, ShareGPT and InstructCoder
```

SGLang is supported for AR decoding, without plugins.

## Develop

```bash
pip install -e ".[dev,modal]"
ruff format --check src tests && ruff check src tests && pyright && pytest -q
```

## Licence

Apache-2.0. `plugins/attn512/fa_pair.py` is generated from FlashAttention and is under its
BSD-3-Clause licence, in the same folder.
