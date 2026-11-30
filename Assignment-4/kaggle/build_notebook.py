"""Create the one-file Kaggle launcher with first-cell configuration."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
STAGES=("prepare","smoke","task2b_train","task1_compress","task2a_attention",
        "task2c_cache","task3_distill","task3_evaluate","collect")

BOOTSTRAP=dedent('''\
import os, sys, pathlib, zipfile, shutil, hashlib
_inputs = pathlib.Path(os.environ.get('PA4_INPUT_ROOT', '/kaggle/input'))
_working = pathlib.Path(os.environ.get('PA4_WORK_ROOT', '/kaggle/working'))
if not _working.is_dir(): _working = pathlib.Path.cwd()

def _first_file(root, pattern):
    return next(iter(sorted(root.glob(pattern))), None) if root.is_dir() else None

def _unpack_attached_zip(filename, destination):
    source = _first_file(_inputs, '**/' + filename)
    if source is None: return None
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        base = destination.resolve()
        for member in archive.infolist():
            if not (base / member.filename).resolve().is_relative_to(base):
                raise ValueError('Unsafe ZIP member: ' + member.filename)
        archive.extractall(destination)
    print('Extracted attached', source, 'to', destination, flush=True)
    return destination

_scheduler_file = _first_file(pathlib.Path.cwd(), 'parallel_pa4.py') or _first_file(_inputs, '**/parallel_pa4.py')
if _scheduler_file is None:
    _extracted = _unpack_attached_zip('Assignment-4-code.zip', _working / 'pa4_code_input')
    _scheduler_file = _first_file(_extracted, '**/parallel_pa4.py') if _extracted else None
_found_code = (_scheduler_file.parent / 'pa4' / 'core.py') if _scheduler_file is not None else None
if _found_code is not None and not _found_code.is_file(): _found_code = None
if _found_code is None:
    _found_code = _first_file(pathlib.Path.cwd(), 'pa4/core.py') or _first_file(_inputs, '**/pa4/core.py')
if _found_code is None:
    _extracted = _unpack_attached_zip('Assignment-4-code.zip', _working / 'pa4_code_input')
    _found_code = _first_file(_extracted, '**/pa4/core.py') if _extracted else None
if _found_code is None:
    raise FileNotFoundError('Attach Assignment-4-code.zip or an extracted folder containing pa4/core.py')
_code = _found_code.parents[1]

_found_assets = _first_file(_inputs, '**/scripts/setup_data.py')
if _found_assets is None:
    _extracted = _unpack_attached_zip('atml-pa4-datasets.zip', _working / 'pa4_assets_input')
    _found_assets = _first_file(_extracted, '**/scripts/setup_data.py') if _extracted else None
if _found_assets is not None:
    os.environ['PA4_ASSET_ROOT'] = str(_found_assets.parents[1])

_runtime_package = _working / 'pa4' / '_runtime_code' / 'pa4'
if PREVIOUS_OUTPUT == 'AUTO' and not (_runtime_package / 'core.py').is_file():
    _prior_runtime = list(_inputs.glob('**/pa4/_runtime_code/pa4/core.py')) if _inputs.is_dir() else []
    if len(_prior_runtime) != 1:
        raise FileNotFoundError('Expected one saved PA4 runtime package in the attached prior output; found ' + str(_prior_runtime))
    shutil.copytree(_prior_runtime[0].parent, _runtime_package, dirs_exist_ok=True)
    print('Restored prior experiment code', _runtime_package, flush=True)
if (_runtime_package / 'core.py').is_file():
    sys.path.insert(0, str(_runtime_package.parent))
    sys.path.insert(1, str(_code))
    print('Resuming with existing experiment code', _runtime_package, flush=True)
else:
    sys.path.insert(0, str(_code))
import pa4
import pa4.core as _pa4_core
if (_runtime_package / 'core.py').is_file():
    if str(_runtime_package) not in pa4.__path__:
        pa4.__path__.insert(0, str(_runtime_package))
    _pa4_core.__file__ = str(_runtime_package / 'core.py')
    _pa4_core._code_hash.cache_clear()
_pa4_core.locate_code = lambda: _code
_pa4_core.locate_assets = lambda: _found_assets.parents[1] if _found_assets is not None else None
from pa4.core import setup, finish
from pa4.runner import preflight, run_stage
from parallel_pa4 import run_parallel_stage
if (_runtime_package / 'core.py').is_file():
    import pa4.visuals as _pa4_visuals
    _original_render = getattr(_pa4_visuals.render, '__wrapped__', _pa4_visuals.render)
    def _render_existing_mqar(output, results, _render=_original_render):
        figure_data = dict(results)
        task2b = dict(results['task2b'])
        task2b['results'] = {run_id: {regime: metrics[regime] for regime in ('near','far','mixed')}
                             for run_id, metrics in task2b['results'].items()}
        figure_data['task2b'] = task2b
        return _render(output, figure_data)
    _render_existing_mqar.__wrapped__ = _original_render
    _pa4_visuals.render = _render_existing_mqar
print('Code:', _code, 'assets:', os.environ.get('PA4_ASSET_ROOT'), flush=True)
ctx = setup(STAGE, RUN_IDS, PREVIOUS_OUTPUT)
if ctx.previous is not None:
    _extra_saved_files = (
        'prepared_assets/data/mqar/mqar_development.jsonl.gz',
        'prepared_assets/data/mqar/mqar_test.jsonl.gz',
        'prepared_assets/data/kv_retrieval/kv_retrieval_cases.jsonl.gz',
        'intervention_decision.json',
    )
    for _name in _extra_saved_files:
        _source = ctx.previous / _name
        if not _source.is_file():
            raise FileNotFoundError('Prior saved output is missing ' + str(_source))
        _target = ctx.output / _name
        if _target.is_file():
            if hashlib.sha256(_source.read_bytes()).digest() != hashlib.sha256(_target.read_bytes()).digest():
                raise ValueError('Conflicting restored file: ' + str(_target))
        else:
            _target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_source, _target)
        print('Preserved saved file', _target, flush=True)
''')

book=nbf.v4.new_notebook()
book.cells=[
    nbf.v4.new_code_cell('STAGE = "smoke"\nRUN_IDS = None\nPREVIOUS_OUTPUT = None\nINTERVENTION_CHOICE = None\nINTERVENTION_PREDICTION = None\nINTERVENTION_EVIDENCE = None',
        metadata={"editable":True,"tags":["configuration"]}),
    nbf.v4.new_markdown_cell("# ATML PA4 — Kaggle run notebook\nEach experiment has a separate cell. Set only the first cell, then Run All. The README and AUDIT list current implementation limits."),
    nbf.v4.new_code_cell(BOOTSTRAP),
    nbf.v4.new_markdown_cell("## Preflight"),
    nbf.v4.new_code_cell("from pa4.mqar_train import record_intervention\nrecord_intervention(ctx, INTERVENTION_CHOICE, INTERVENTION_PREDICTION, INTERVENTION_EVIDENCE)\npreflight(ctx)\nPENDING = []"),
]
for stage in STAGES:
    runner="run_parallel_stage" if stage in ("task1_compress","task2a_attention","task2c_cache","task3_distill","task3_evaluate") else "run_stage"
    book.cells.append(nbf.v4.new_markdown_cell(f"## {stage}"))
    book.cells.append(nbf.v4.new_code_cell(
        f"if STAGE in ('{stage}', 'all'):\n    try:\n        {runner}(ctx, '{stage}')\n    except (FileNotFoundError, NotImplementedError) as exc:\n        if STAGE != 'all': raise\n        PENDING.append(('{stage}', str(exc)))\n        print('PENDING {stage}:', exc, flush=True)\nelse:\n    print('Skipping {stage}', flush=True)"))
book.cells.extend([nbf.v4.new_markdown_cell("## Completion"),nbf.v4.new_code_cell("finish(ctx)\nif STAGE == 'all' and not (ctx.output / 'intervention_decision.json').is_file():\n    PENDING.append(('task2b_intervention_and_final', \"After inspecting development curves, set STAGE='task2b_train', RUN_IDS to the three intervention IDs, and fill INTERVENTION_CHOICE, INTERVENTION_PREDICTION, INTERVENTION_EVIDENCE in this first cell.\"))\nif PENDING:\n    print('Incomplete stages and next first-cell invocations:', PENDING, flush=True)\n    raise RuntimeError('The selected all pipeline is incomplete; see pending stages above')")])
book.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
               "language_info":{"name":"python"}}
target=ROOT/"kaggle"/"PA4_Run.ipynb"
nbf.write(book,target)
print(target)
