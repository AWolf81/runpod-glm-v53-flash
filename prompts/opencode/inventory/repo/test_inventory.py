import pytest

from inventory import Inventory


def test_add_and_quantity():
    inv = Inventory()
    inv.add("apple", 3)
    inv.add("apple", 2)
    assert inv.quantity("apple") == 5
    assert inv.quantity("pear") == 0


def test_remove_more_than_in_stock_raises_and_keeps_stock():
    inv = Inventory()
    inv.add("apple", 3)
    with pytest.raises(ValueError):
        inv.remove("apple", 4)
    assert inv.quantity("apple") == 3


def test_remove_unknown_item_raises():
    inv = Inventory()
    with pytest.raises(KeyError):
        inv.remove("pear", 1)


def test_removing_everything_drops_the_item():
    inv = Inventory()
    inv.add("apple", 2)
    inv.remove("apple", 2)
    assert inv.quantity("apple") == 0
    assert inv.low_stock(1) == []


def test_low_stock_sorted_by_quantity_then_name():
    inv = Inventory()
    inv.add("pear", 2)
    inv.add("apple", 2)
    inv.add("fig", 1)
    inv.add("kiwi", 9)
    assert inv.low_stock(3) == ["fig", "apple", "pear"]
