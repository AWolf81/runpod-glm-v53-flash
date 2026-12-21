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
        current = self._stock[name]
        if quantity > current:
            raise ValueError("cannot remove more than is in stock")
        remaining = current - quantity
        if remaining == 0:
            del self._stock[name]
        else:
            self._stock[name] = remaining

    def low_stock(self, threshold):
        return [
            name
            for name, qty in sorted(self._stock.items(), key=lambda item: (item[1], item[0]))
            if qty < threshold
        ]

    def quantity(self, name):
        return self._stock.get(name, 0)

    def total(self):
        return sum(self._stock.values())
