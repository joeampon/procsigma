# Running the tests on Windows

CI now runs the test suite on `windows-latest` (Python 3.12) for every pull request. To run it on
your own Windows machine as well, use PowerShell. You need Git and Python 3.11, 3.12 or 3.13
from python.org (the `py` launcher comes with it).

```powershell
git clone https://github.com/joeampon/procsigma.git
cd procsigma
git config core.autocrlf          # note the answer; .gitattributes keeps data files LF anyway
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # only if activation is refused
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
ruff check .
pytest -q -rfE 2>&1 | Tee-Object pytest-windows.txt
```

To test a pull request before it merges, run `git fetch origin <branch>` and
`git checkout <branch>` after `cd procsigma`, then the rest as above.

The full suite takes about 10 minutes on a laptop (B1 and the leave-one-study-out checks are
the slow parts). `pytest-windows.txt` holds the result; the last line says how many passed.

Things that are most likely to differ on Windows, and the tests that check them:

- Line endings of the pinned data files: `test_*_dataset_is_the_published_one` and the
  flowsheet round-trip tests (`tests/test_flowsheet.py`).
- JAX, `thermo` and CoolProp wheels: a failure at `pip install` rather than in a test.
