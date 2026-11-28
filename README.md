# atom
surrogate atomization model
python -m pip install --no-build-isolation -e .
python -m pip uninstall atom
rm -rf build build-tests

from atom import CanteraGas
CanteraGas('gri30.yaml').getTP()