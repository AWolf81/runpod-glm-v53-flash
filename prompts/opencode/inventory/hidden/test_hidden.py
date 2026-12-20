# Held back from the agent: run after it finishes, against its inventory.py.
import pytest

from inventory import Inventory


def test_partial_remove():
    inv = Inventory()
    inv.add("apple", 5)
    inv.remove("apple", 2)
    assert inv.quantity("apple") == 3
    assert inv.total() == 3


def test_failed_remove_changes_nothing_anywhere():
    inv = Inventory()
    inv.add("apple", 1)
    inv.add("pear", 4)
    with pytest.raises(ValueError):
        inv.remove("pear", 5)
    assert (inv.quantity("apple"), inv.quantity("pear"), inv.total()) == (1, 4, 5)


def test_low_stock_threshold_is_exclusive_and_empty_inventory():
    inv = Inventory()
    assert inv.low_stock(10) == []
    inv.add("apple", 3)
    assert inv.low_stock(3) == []
    assert inv.low_stock(4) == ["apple"]


def test_remove_rejects_non_positive_quantity():
    inv = Inventory()
    inv.add("apple", 1)
    with pytest.raises(ValueError):
        inv.remove("apple", 0)
    assert inv.quantity("apple") == 1


def test_low_stock_does_not_list_removed_items():
    inv = Inventory()
    inv.add("apple", 1)
    inv.add("pear", 1)
    inv.remove("apple", 1)
    assert inv.low_stock(5) == ["pear"]
