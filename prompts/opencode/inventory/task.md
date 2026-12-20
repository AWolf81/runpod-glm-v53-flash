This repository has a small `Inventory` class in `inventory.py` with tests in `test_inventory.py`.

1. Fix `remove`: removing more than is in stock must raise `ValueError` and leave the stock unchanged; removing an
   item that is not in stock at all must raise `KeyError`. An item whose quantity reaches 0 is dropped.
2. Add `low_stock(threshold)`: the names of the items whose quantity is below `threshold`, sorted by quantity, then
   by name.
3. Run the tests with `python -m pytest -q` and make them all pass. Do not change the tests.
