# atom 
surrogate atomization model 

python -m pip install -e . --no-deps --no-build-isolation             # core dependencies only
python -m pip install -e ".[dev]" --no-deps --no-build-isolation       # core + pytest, ruff
python -m pip install -e ".[dev,plot]" --no-deps --no-build-isolation  # core + both groups

pip uninstall atom