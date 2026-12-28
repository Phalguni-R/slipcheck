from decimal import Decimal

SUPPLIERS = [
    "Green Valley Produce",
    "Lakeshore Foods",
    "Niagara Fresh Distributors",
    "Empire Dairy Co.",
    "Buffalo Wholesale Grocers",
    "Erie Meat & Poultry",
]

RECEIVERS = ["J. Patel", "M. Rossi", "A. Chen", "D. Okafor", "S. Kim", "L. Garcia"]

# product name -> (unit, normal price per unit)
CATALOG = {
    "Roma Tomatoes": ("case", Decimal("18.50")),
    "Yellow Onions": ("bag", Decimal("14.00")),
    "Russet Potatoes": ("bag", Decimal("16.75")),
    "Romaine Lettuce": ("case", Decimal("32.00")),
    "Green Bell Peppers": ("case", Decimal("27.50")),
    "Garlic Peeled": ("jar", Decimal("9.25")),
    "Cilantro": ("bunch", Decimal("1.20")),
    "Lemons": ("case", Decimal("38.00")),
    "Whole Milk": ("gal", Decimal("4.10")),
    "Heavy Cream": ("qt", Decimal("5.60")),
    "Unsalted Butter": ("lb", Decimal("4.95")),
    "Shredded Mozzarella": ("bag", Decimal("21.40")),
    "Large Eggs": ("case", Decimal("44.00")),
    "Chicken Breast": ("lb", Decimal("3.85")),
    "Ground Beef": ("lb", Decimal("5.20")),
    "Basmati Rice": ("bag", Decimal("29.00")),
    "All Purpose Flour": ("bag", Decimal("18.25")),
    "Canola Oil": ("jug", Decimal("31.50")),
    "Granulated Sugar": ("bag", Decimal("22.80")),
    "Canned Chickpeas": ("case", Decimal("24.60")),
}

# correct name -> deliberate misspelling (used as a "reads or guesses" trap)
MISSPELLINGS = {
    "Roma Tomatoes": "Roma Tomatos",
    "Romaine Lettuce": "Romain Lettuce",
    "Green Bell Peppers": "Green Bell Pepers",
    "Cilantro": "Cilantero",
    "Shredded Mozzarella": "Shredded Mozarella",
    "Chicken Breast": "Chiken Breast",
    "Basmati Rice": "Basmatti Rice",
    "Granulated Sugar": "Granulated Suger",
}
