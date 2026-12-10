"""Run the submitted analysis, figure, and table scripts on supplied inputs."""
import os
import subprocess
import sys
from pathlib import Path
from config import PACKAGE, OUTPUT

STEPS = [
    *sorted((PACKAGE / 'pipeline/03_statistics').glob('*.py')),
    PACKAGE / 'pipeline/04_figures/fig1.py',
    *(PACKAGE / 'pipeline/04_figures' / f'fig_{name}.py'
      for name in ('fig3', 'fig4', 'si1', 'si2', 'si3', 'si4')),
    PACKAGE / 'pipeline/05_tables/table_s1.py',
    PACKAGE / 'pipeline/05_tables/numbers_for_text.py',
]

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        env = os.environ.copy()
        env['PYTHONPATH'] = str(PACKAGE)
        env['PERSPECTIVE_STEP'] = step.name
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        command = [sys.executable, '-B', str(step)]
        if step.parent.name == '04_figures' and step.name != 'fig1.py':
            command += ['--output-dir', str(OUTPUT / 'figures')]
        result = subprocess.run(command, cwd=PACKAGE, env=env, check=False)
        print(step.name, result.returncode, flush=True)
        if result.returncode:
            return result.returncode
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
