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
        if name not in self._stock:
            raise KeyError(name)
        remaining = self._stock[name] - quantity
        if remaining < 0:
            raise ValueError("cannot remove more than is in stock")
        if remaining == 0:
            del self._stock[name]
        else:
            self._stock[name] = remaining

    def low_stock(self, threshold):
        below = [(name, qty) for name, qty in self._stock.items() if qty < threshold]
        below.sort(key=lambda item: (item[1], item[0]))
        return [name for name, _ in below]

    def quantity(self, name):
        return self._stock.get(name, 0)

    def total(self):
        return sum(self._stock.values())
