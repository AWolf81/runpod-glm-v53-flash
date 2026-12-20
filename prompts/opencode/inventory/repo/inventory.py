"""A small stock-keeping module (the OpenCode test's starting code)."""


class Inventory:
    def __init__(self):
        self._stock = {}

    def add(self, name, quantity):
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        self._stock[name] = self._stock.get(name, 0) + quantity

    def remove(self, name, quantity):
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        self._stock[name] = self._stock.get(name, 0) - quantity

    def quantity(self, name):
        return self._stock.get(name, 0)

    def total(self):
        return sum(self._stock.values())
