"""Preserve initial run, then rerun without concurrent regression GPU work."""
from pathlib import Path
import shutil
from run_qwen_layer import main

root=Path(__file__).parent/'qwen_results'
shutil.copyfile(root/'results.json',root/'results_initial_last_case_overlapped_regression.json')
raise SystemExit(main())
