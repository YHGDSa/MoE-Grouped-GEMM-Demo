"""Create a new delivery snapshot; never overwrite historical Supervisor snapshots."""
import hashlib
import json
from pathlib import Path
project=Path(__file__).resolve().parents[1]
files=[project/'README.md',project/'moe_stage1/QWEN_LAYER_RESULTS.md',
       project/'moe_stage1/docs/qwen_single_layer_plan.md',
       project/'moe_stage1/tests/test_qwen_adapter.py']
files+=list((project/'moe_stage1/adapters').glob('*.py'))
files += [project/'moe_stage1'/name for name in ['fetch_qwen.py','qwen_preflight.py','qwen_validation.py',
          'run_qwen_layer.py','rerun_qwen_clean.py','measure_qwen_validation_memory.py',
          'audit_qwen_artifacts.py','qwen_report_tables.py','qwen_summary.py','snapshot_qwen_delivery.py']]
files += [p for p in (project/'moe_stage1/qwen_results').iterdir() if p.is_file() and p.name!='delivery_manifest.json']
manifest={str(p.relative_to(project)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(project/'moe_stage1/qwen_results/delivery_manifest.json').write_text(json.dumps(manifest,indent=2))
print('new Qwen delivery snapshot entries',len(manifest))
