class GroceryManager:
    def __init__(self):
        self.items = {}

    def add_item(self, item, quantity, price):
        if quantity <= 0 or price < 0:
            raise ValueError("Quantity must be positive and price cannot be negative")
        if item in self.items:
            self.items[item]["quantity"] += quantity
            self.items[item]["price"] = price
        else:
            self.items[item] = {"quantity": quantity, "price": price}
        print(f"Added {quantity} x {item} at {price:.2f} each")

    def remove_item(self, item):
        if item not in self.items:
            print(f"Error: '{item}' does not exist in the list")
            return False
        del self.items[item]
        print(f"Removed {item}")
        return True

    def view_list(self):
        if not self.items:
            print("The grocery list is empty")
            return
        print(f"{'Item':<15}{'Qty':>5}{'Price':>10}{'Subtotal':>11}")
        for name, d in self.items.items():
            print(f"{name:<15}{d['quantity']:>5}{d['price']:>10.2f}{d['quantity'] * d['price']:>11.2f}")

    def calculate_total(self):
        return sum(d["quantity"] * d["price"] for d in self.items.values())


manager = GroceryManager()
manager.add_item("Milk", 2, 3.50)
manager.add_item("Bread", 1, 2.25)
manager.add_item("Eggs", 12, 0.30)
manager.add_item("Apples", 6, 0.80)
manager.add_item("Milk", 1, 3.50)
print()
manager.view_list()
print()
print(f"Total cost: {manager.calculate_total():.2f}")
print()
manager.remove_item("Bread")
manager.remove_item("Chocolate")
try:
    manager.add_item("Rice", -2, 5.00)
except ValueError as e:
    print("Error:", e)
print()
manager.view_list()
print()
print(f"Total cost: {manager.calculate_total():.2f}")
