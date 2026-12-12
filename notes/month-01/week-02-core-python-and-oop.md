# Week 2: Core Python and Object-Oriented Programming

[⬅ Week 1](week-01-tools-and-python-basics.md) · [Month 1 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 3 ➡](week-03-numpy.md)

> **Goal of this week:** learn the Python tools you will use in every AI project: functions, data structures, classes, and files.
> **Time:** 10–14 hours · **Deliverable:** a command-line expense tracker using classes and file storage.

---

## 📑 Contents

1. [Functions](#1-functions-)
2. [Lambda functions](#2-lambda-functions-)
3. [Comprehensions](#3-comprehensions-)
4. [Data structures: list, tuple, dict, set](#4-data-structures-)
5. [Strings in more depth](#5-strings-in-more-depth-)
6. [File I/O, JSON, CSV](#6-file-io-json-and-csv-)
7. [Error handling](#7-error-handling-tryexcept-)
8. [Modules and imports](#8-modules-and-imports-)
9. [Classes and OOP](#9-classes-and-object-oriented-programming-)
10. [Project: expense tracker](#10-project-expense-tracker)
11. [Practice exercises](#11-practice-exercises)
12. [Common mistakes](#12-common-mistakes)
13. [Self-check](#13-self-check)

---

## 1. Functions 🔴

A **function** is a named block of code you can reuse. Write it once, call it many times.

```python
def greet(name):
    return f"Hello, {name}!"

print(greet("Asha"))    # Hello, Asha!
```

Parts of a function:

```text
def  function_name ( parameters ) :
    body
    return result
```

- **Parameters** are the input names in the definition. **Arguments** are the actual values you pass.
- `return` sends a value back. Without `return`, the function gives back `None`.
- `print` shows something on screen. `return` hands a value to the caller. They are not the same.

### Default values

```python
def power(base, exponent=2):
    return base ** exponent

print(power(5))        # 25  (uses default exponent=2)
print(power(5, 3))     # 125
```

### Positional and keyword arguments

```python
def describe(name, age, city):
    return f"{name}, {age}, {city}"

print(describe("Ravi", 30, "Pune"))                 # by position
print(describe(city="Pune", name="Ravi", age=30))   # by keyword (order free)
```

### `*args` and `**kwargs` 🔴

- `*args` collects extra positional arguments into a **tuple**.
- `**kwargs` collects extra keyword arguments into a **dict**.

```python
def total(*numbers):
    return sum(numbers)

print(total(1, 2, 3, 4))   # 10

def show(**info):
    for key, value in info.items():
        print(key, "=", value)

show(name="Asha", role="student")
# name = Asha
# role = student
```

You will see these constantly in AI libraries, e.g. `model(x, **options)`.

### Returning several values

```python
def min_max(values):
    return min(values), max(values)    # actually returns a tuple

low, high = min_max([4, 9, 1, 7])
print(low, high)    # 1 9
```

### Scope: where a variable lives

```python
x = 10                 # global

def f():
    x = 5              # a different, local x
    return x

print(f())   # 5
print(x)     # 10  (unchanged)
```

Variables made inside a function stay inside it. Avoid changing globals.

### Docstrings

```python
def area(radius):
    """Return the area of a circle with the given radius."""
    return 3.14159 * radius ** 2
```

### Mutable default trap ⚠️

```python
# WRONG
def add_item(item, box=[]):
    box.append(item)
    return box

print(add_item(1))   # [1]
print(add_item(2))   # [1, 2]   <- surprise: same list reused

# RIGHT
def add_item(item, box=None):
    if box is None:
        box = []
    box.append(item)
    return box
```

---

## 2. Lambda functions 🔴

A **lambda** is a tiny unnamed function in one line.

```python
square = lambda x: x * x
print(square(6))    # 36
```

They shine as quick helpers for `sorted`, `map`, and `filter`:

```python
students = [("Asha", 82), ("Ravi", 91), ("Meera", 75)]

# sort by score, highest first
print(sorted(students, key=lambda s: s[1], reverse=True))
# [('Ravi', 91), ('Asha', 82), ('Meera', 75)]

nums = [1, 2, 3, 4, 5, 6]
print(list(map(lambda n: n * 10, nums)))        # [10, 20, 30, 40, 50, 60]
print(list(filter(lambda n: n % 2 == 0, nums))) # [2, 4, 6]
```

> Use `def` when the logic needs more than one line. Lambdas are for tiny things.

---

## 3. Comprehensions 🔴

A **comprehension** builds a collection in one readable line.

### List comprehension

```python
squares = [n * n for n in range(1, 6)]
print(squares)      # [1, 4, 9, 16, 25]
```

Same as:

```python
squares = []
for n in range(1, 6):
    squares.append(n * n)
```

With a condition:

```python
evens = [n for n in range(1, 11) if n % 2 == 0]
print(evens)        # [2, 4, 6, 8, 10]
```

With if/else (the `else` goes **before** the `for`):

```python
labels = ["even" if n % 2 == 0 else "odd" for n in range(1, 5)]
print(labels)       # ['odd', 'even', 'odd', 'even']
```

### Dict and set comprehensions

```python
words = ["apple", "kiwi", "banana"]
lengths = {w: len(w) for w in words}
print(lengths)      # {'apple': 5, 'kiwi': 4, 'banana': 6}

unique_first = {w[0] for w in words}
print(unique_first) # {'a', 'k', 'b'} (order may vary)
```

### Nested example: flatten a grid

```python
grid = [[1, 2], [3, 4], [5, 6]]
flat = [value for row in grid for value in row]
print(flat)         # [1, 2, 3, 4, 5, 6]
```

> If a comprehension gets hard to read, use a normal loop.

---

## 4. Data structures 🔴

### Overview

| Type | Syntax | Ordered | Changeable | Duplicates | Use it for |
|---|---|:---:|:---:|:---:|---|
| `list` | `[1, 2, 3]` | ✅ | ✅ | ✅ | A collection you add to or change |
| `tuple` | `(1, 2, 3)` | ✅ | ❌ | ✅ | Fixed groups, e.g. coordinates |
| `dict` | `{"a": 1}` | ✅ (insertion) | ✅ | keys unique | Lookup by name |
| `set` | `{1, 2, 3}` | ❌ | ✅ | ❌ | Unique items, fast membership |

### 4.1 Lists

```python
fruits = ["apple", "mango", "kiwi"]

fruits.append("grape")          # add to end
fruits.insert(1, "banana")      # add at position 1
fruits.remove("kiwi")           # remove by value
last = fruits.pop()             # remove and return last
print(fruits)                   # ['apple', 'banana', 'mango']

print(fruits[0])                # apple
print(fruits[-1])               # mango
print(fruits[0:2])              # ['apple', 'banana']
print(len(fruits))              # 3
print("mango" in fruits)        # True

fruits.sort()                   # sorts in place
print(sorted(fruits, reverse=True))   # new sorted list
```

⚠️ **Copying a list:**

```python
a = [1, 2, 3]
b = a            # NOT a copy, both names point to the same list
b.append(4)
print(a)         # [1, 2, 3, 4]

c = a.copy()     # a real copy
c.append(5)
print(a)         # [1, 2, 3, 4]  (unchanged)
```

Useful loops:

```python
for i, fruit in enumerate(fruits):
    print(i, fruit)

names = ["Asha", "Ravi"]
scores = [82, 91]
for n, s in zip(names, scores):
    print(n, s)
```

### 4.2 Tuples

```python
point = (3, 4)
x, y = point            # unpacking
print(x, y)             # 3 4
# point[0] = 9          # ERROR: tuples cannot change
```

Why use them? They are safe from accidental changes, and can be dictionary keys. Many functions return tuples (e.g. image shape `(224, 224, 3)`).

### 4.3 Dictionaries

A dict stores **key → value** pairs, like a phone book.

```python
student = {"name": "Asha", "age": 21, "city": "Pune"}

print(student["name"])              # Asha
print(student.get("phone"))         # None  (no error if missing)
print(student.get("phone", "n/a"))  # n/a

student["age"] = 22                 # change
student["email"] = "a@x.com"        # add
del student["city"]                 # delete

for key, value in student.items():
    print(key, "->", value)

print(list(student.keys()))
print(list(student.values()))
print("name" in student)             # True (checks keys)
```

**Counting with a dict** (very common):

```python
text = "banana"
counts = {}
for ch in text:
    counts[ch] = counts.get(ch, 0) + 1
print(counts)       # {'b': 1, 'a': 3, 'n': 2}
```

Shortcut: `from collections import Counter; Counter("banana")`.

**Nested dicts** model real data:

```python
db = {
    "asha": {"age": 21, "marks": [80, 90]},
    "ravi": {"age": 23, "marks": [70, 85]},
}
print(db["asha"]["marks"][1])   # 90
```

### 4.4 Sets

```python
a = {1, 2, 3, 4}
b = {3, 4, 5}

print(a | b)    # union          {1, 2, 3, 4, 5}
print(a & b)    # intersection   {3, 4}
print(a - b)    # difference     {1, 2}

print(set([1, 1, 2, 2, 3]))   # {1, 2, 3}  <- removes duplicates
```

Membership checks are very fast in sets (`x in my_set`).

### Choosing the right one

- Need order and changes → **list**
- Fixed record → **tuple**
- Look up by a name → **dict**
- Remove duplicates or check "is it in there?" → **set**

---

## 5. Strings in more depth 🟡

```python
s = "  Data Science, AI; ML  "
print(s.strip())                   # 'Data Science, AI; ML'
print(s.strip().split(", "))       # ['Data Science', 'AI; ML']
print(", ".join(["a", "b", "c"]))  # a, b, c
print("ai".center(10, "*"))        # ****ai****
print("python".startswith("py"))   # True
print("a-b-c".replace("-", ""))    # abc
print("Hello".find("l"))           # 2   (-1 if not found)
print("5".zfill(3))                # 005
```

Formatting numbers:

```python
price = 1234.5
print(f"{price:,.2f}")    # 1,234.50
print(f"{0.256:.1%}")     # 25.6%
print(f"{42:05d}")        # 00042
```

---

## 6. File I/O, JSON and CSV 🟡

### Read and write text files

Always use `with`. It closes the file for you, even if an error occurs.

```python
# write (creates or overwrites)
with open("notes.txt", "w", encoding="utf-8") as f:
    f.write("line one\n")
    f.write("line two\n")

# append
with open("notes.txt", "a", encoding="utf-8") as f:
    f.write("line three\n")

# read everything
with open("notes.txt", "r", encoding="utf-8") as f:
    content = f.read()
print(content)

# read line by line
with open("notes.txt", encoding="utf-8") as f:
    for line in f:
        print(line.strip())
```

| Mode | Meaning |
|---|---|
| `"r"` | read (default) |
| `"w"` | write, erases existing content |
| `"a"` | append to the end |

### Paths with `pathlib`

```python
from pathlib import Path

p = Path("data") / "expenses.json"
print(p.exists())
p.parent.mkdir(exist_ok=True)     # make the folder if missing
```

### JSON: data as text

JSON looks like a Python dict. It is the standard format for APIs and config files.

```python
import json

data = {"name": "Asha", "scores": [80, 90], "active": True}

with open("student.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

with open("student.json", encoding="utf-8") as f:
    loaded = json.load(f)

print(loaded["scores"])    # [80, 90]
```

String versions: `json.dumps(obj)` → text, `json.loads(text)` → Python object.

### CSV: tables as text

```python
import csv

rows = [
    {"item": "tea", "price": 20},
    {"item": "coffee", "price": 35},
]

with open("menu.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["item", "price"])
    writer.writeheader()
    writer.writerows(rows)

with open("menu.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        print(row["item"], int(row["price"]) + 5)
```

Note: CSV reads everything as text, so convert numbers yourself. In Week 4 pandas will do this for you.

---

## 7. Error handling (try/except) 🟡

Programs fail. Handle it instead of crashing.

```python
try:
    age = int(input("Age: "))
    print(100 / age)
except ValueError:
    print("Please type a number.")
except ZeroDivisionError:
    print("Age cannot be zero.")
else:
    print("No problems.")
finally:
    print("Done.")        # always runs
```

Raise your own error:

```python
def withdraw(balance, amount):
    if amount > balance:
        raise ValueError("Not enough balance")
    return balance - amount
```

Retry-until-valid pattern:

```python
while True:
    try:
        amount = float(input("Amount: "))
        break
    except ValueError:
        print("Enter a valid number.")
```

> ✅ Catch **specific** errors. Avoid a bare `except:` because it hides real bugs.

---

## 8. Modules and imports 🟡

A **module** is just a `.py` file. A **package** is a folder of modules.

```python
import math
print(math.sqrt(16))        # 4.0

from random import randint
print(randint(1, 6))

import datetime as dt
print(dt.date.today())
```

### Make your own module

`helpers.py`:

```python
def square(x):
    return x * x
```

`main.py` (in the same folder):

```python
from helpers import square
print(square(5))     # 25
```

### The `__main__` guard

```python
def main():
    print("running")

if __name__ == "__main__":
    main()
```

Code under the guard runs only when you run the file directly, not when another file imports it.

### Handy standard library

| Module | Use |
|---|---|
| `math` | sqrt, log, pi |
| `random` | random numbers |
| `datetime` | dates and times |
| `json`, `csv` | data files |
| `pathlib` | file paths |
| `collections` | `Counter`, `defaultdict` |
| `os`, `sys` | system info |

---

## 9. Classes and object-oriented programming 🔴

### Why OOP matters for AI

PyTorch models are classes (`class MyModel(nn.Module)`). You must read and write them comfortably.

### Idea in plain words

- A **class** is a blueprint (like a house plan).
- An **object** (instance) is something built from it (an actual house).
- **Attributes** are the data an object holds. **Methods** are the actions it can do.

### First class

```python
class Dog:
    def __init__(self, name, age):     # runs when you create a Dog
        self.name = name               # attributes
        self.age = age

    def bark(self):                    # a method
        return f"{self.name} says woof"

    def birthday(self):
        self.age += 1

d = Dog("Bruno", 3)
print(d.name)        # Bruno
print(d.bark())      # Bruno says woof
d.birthday()
print(d.age)         # 4
```

- `__init__` is the **constructor**.
- `self` means "this object". It is always the first parameter of a method.

### Real example: a bank account

```python
class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.balance += amount

    def withdraw(self, amount):
        if amount > self.balance:
            raise ValueError("Insufficient funds")
        self.balance -= amount

    def __str__(self):
        return f"{self.owner}: {self.balance}"

acc = BankAccount("Asha", 1000)
acc.deposit(500)
acc.withdraw(200)
print(acc)           # Asha: 1300
```

### Dunder (special) methods 🔴

Methods with double underscores let your objects work with Python's built-in features.

| Method | Triggered by | Purpose |
|---|---|---|
| `__init__` | `Dog(...)` | create the object |
| `__str__` | `print(obj)` | friendly text |
| `__repr__` | debugging view | developer text |
| `__len__` | `len(obj)` | size |
| `__getitem__` | `obj[i]` | indexing |
| `__call__` | `obj(x)` | use object like a function |
| `__add__` | `a + b` | custom addition |
| `__eq__` | `a == b` | custom equality |

Example:

```python
class Vector:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"

print(Vector(1, 2) + Vector(3, 4))     # Vector(4, 6)
```

> 🔑 In PyTorch, `model(x)` works because `nn.Module` defines `__call__`. You will see this in Month 5.

### Inheritance

A **child class** reuses and extends a **parent class**.

```python
class Animal:
    def __init__(self, name):
        self.name = name

    def speak(self):
        return "..."

class Dog(Animal):
    def speak(self):                 # override
        return f"{self.name}: woof"

class Cat(Animal):
    def __init__(self, name, indoor=True):
        super().__init__(name)       # call the parent constructor
        self.indoor = indoor

    def speak(self):
        return f"{self.name}: meow"

for pet in [Dog("Bruno"), Cat("Mimi")]:
    print(pet.speak())
```

Output:

```text
Bruno: woof
Mimi: meow
```

This is **polymorphism**: different classes respond to the same method name.

### Class vs instance attributes, and class methods

```python
class Counter:
    total_created = 0                 # shared by all objects

    def __init__(self):
        Counter.total_created += 1

    @classmethod
    def how_many(cls):
        return cls.total_created

    @staticmethod
    def is_valid(n):                  # doesn't need self or cls
        return n >= 0

Counter(); Counter()
print(Counter.how_many())      # 2
```

### Encapsulation (convention)

A leading underscore, like `_balance`, says "internal, please don't touch". Python trusts you rather than blocking you.

### Composition vs inheritance

"Has-a" is often better than "is-a". An `ExpenseTracker` **has** many `Expense` objects. It does not inherit from `Expense`.

---

## 10. Project: expense tracker

**Goal:** a command-line app to add expenses, list them, see totals by category, and save to a file so data survives restarts.

### Plan (think before you code)

1. **Expense** class: amount, category, note, date. Can turn into a dict and back.
2. **ExpenseTracker** class: holds a list of expenses, loads and saves JSON, adds, totals.
3. **main()**: a menu loop.

### Folder

```text
expense-tracker/
├── tracker.py
├── expenses.json      (created automatically)
└── README.md
```

### Full code: `tracker.py`

```python
import json
from datetime import date
from pathlib import Path


class Expense:
    """One spending record."""

    def __init__(self, amount, category, note="", when=None):
        self.amount = float(amount)
        self.category = category.strip().lower()
        self.note = note.strip()
        self.when = when or date.today().isoformat()

    def to_dict(self):
        return {
            "amount": self.amount,
            "category": self.category,
            "note": self.note,
            "when": self.when,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["amount"], data["category"], data["note"], data["when"])

    def __str__(self):
        return f"{self.when} | {self.category:<10} | {self.amount:>9.2f} | {self.note}"


class ExpenseTracker:
    """Stores expenses and keeps them in a JSON file."""

    def __init__(self, path="expenses.json"):
        self.path = Path(path)
        self.expenses = []
        self.load()

    def load(self):
        if not self.path.exists():
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                self.expenses = [Expense.from_dict(d) for d in json.load(f)]
        except (json.JSONDecodeError, KeyError):
            print("Warning: data file is damaged. Starting empty.")
            self.expenses = []

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([e.to_dict() for e in self.expenses], f, indent=2)

    def add(self, amount, category, note=""):
        if float(amount) <= 0:
            raise ValueError("Amount must be positive")
        self.expenses.append(Expense(amount, category, note))
        self.save()

    def total(self):
        return sum(e.amount for e in self.expenses)

    def by_category(self):
        totals = {}
        for e in self.expenses:
            totals[e.category] = totals.get(e.category, 0) + e.amount
        return totals


def ask_amount():
    while True:
        try:
            return float(input("Amount: "))
        except ValueError:
            print("Please enter a number.")


def main():
    tracker = ExpenseTracker()
    menu = """
1) Add expense
2) List expenses
3) Totals by category
4) Grand total
5) Quit
"""
    while True:
        print(menu)
        choice = input("Choose: ").strip()

        if choice == "1":
            amount = ask_amount()
            category = input("Category (food, travel, ...): ")
            note = input("Note (optional): ")
            try:
                tracker.add(amount, category, note)
                print("Saved.")
            except ValueError as err:
                print("Error:", err)

        elif choice == "2":
            if not tracker.expenses:
                print("No expenses yet.")
            for e in tracker.expenses:
                print(e)

        elif choice == "3":
            for cat, amt in sorted(tracker.by_category().items(),
                                   key=lambda item: item[1], reverse=True):
                print(f"{cat:<12} {amt:>10.2f}")

        elif choice == "4":
            print(f"Total spent: {tracker.total():.2f}")

        elif choice == "5":
            print("Bye.")
            break

        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
```

Run it:

```bat
python tracker.py
```

### Sample session

```text
Choose: 1
Amount: 250
Category (food, travel, ...): Food
Note (optional): lunch
Saved.

Choose: 3
food            250.00
```

### What each Week 2 topic did here

| Topic | Where you used it |
|---|---|
| Functions, default args | `ask_amount`, `Expense(note="")` |
| Dict | `by_category` totals, `to_dict` |
| List comprehension | loading and saving expense lists |
| Lambda | sorting categories by amount |
| Classes, `__str__` | `Expense`, `ExpenseTracker` |
| `@classmethod` | `Expense.from_dict` |
| File I/O and JSON | `load`, `save` |
| try/except | invalid numbers, damaged file |
| Modules | `json`, `datetime`, `pathlib` |
| `__main__` guard | bottom of the file |

### Extensions (optional)

- Delete an expense by number.
- Filter by month.
- Export to CSV.
- Add a monthly budget warning.

### Deliverable checklist

- [ ] The app runs and keeps data after you close and reopen it.
- [ ] README says what it does and how to run it.
- [ ] Pushed to GitHub.

---

## 11. Practice exercises

1. Write `is_prime(n)` and use it to list primes under 50.
2. Write `word_count(text)` returning a dict of word → count.
3. Use a list comprehension to get squares of odd numbers 1–15.
4. Remove duplicates from `[3, 1, 3, 2, 1]` and keep order. (Hint: `dict.fromkeys`.)
5. Invert a dict: `{"a": 1, "b": 2}` → `{1: "a", 2: "b"}`.
6. Write a function `stats(*nums)` returning mean, min, max.
7. Read a text file and print its longest line.
8. Make a `Rectangle` class with `area()` and `perimeter()`.
9. Make a `Shape` parent and `Circle`, `Square` children with `area()`.
10. Write a `Stack` class with `push`, `pop`, `peek`, and `__len__`.
11. Save a list of dicts to JSON, then load it and print the names.
12. Make a function that retries asking for a positive integer until valid.

### Sample solutions

```python
# 2
def word_count(text):
    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts

# 4
print(list(dict.fromkeys([3, 1, 3, 2, 1])))     # [3, 1, 2]

# 5
d = {"a": 1, "b": 2}
print({v: k for k, v in d.items()})

# 10
class Stack:
    def __init__(self):
        self._items = []
    def push(self, x):
        self._items.append(x)
    def pop(self):
        return self._items.pop()
    def peek(self):
        return self._items[-1]
    def __len__(self):
        return len(self._items)
```

---

## 12. Common mistakes

| Mistake | Fix |
|---|---|
| Forgetting `self` in a method | Always add it as the first parameter |
| Forgetting `return` | The function gives back `None` |
| Mutable default arguments | Use `None` and create inside |
| `b = a` to copy a list | Use `a.copy()` |
| Modifying a list while looping over it | Loop over a copy or build a new list |
| Opening a file without `with` | Use `with open(...)` |
| Bare `except:` | Catch a specific exception |
| `KeyError` on a dict | Use `.get()` |

---

## 13. Self-check

- [ ] I can write a function with default arguments, `*args`, and `**kwargs`.
- [ ] I can turn a loop into a list comprehension and back.
- [ ] I can explain when to use a list, tuple, dict, or set.
- [ ] I can read and write text, JSON, and CSV files.
- [ ] I can write `try/except` for a specific error.
- [ ] I can write a class with `__init__`, methods, and `__str__`.
- [ ] I can write a child class that overrides a method.
- [ ] My expense tracker works and is on GitHub.

### Quick quiz

1. What does `[n*n for n in range(3)]` give? **[0, 1, 4]**
2. What is the difference between `list` and `tuple`? **Lists can change, tuples cannot.**
3. What is `self`? **The object the method is called on.**
4. Which structure removes duplicates? **set**
5. Why use `with open(...)`? **It closes the file automatically.**

[⬅ Week 1](week-01-tools-and-python-basics.md) · [Month 1 index](README.md) · [Next: Week 3 ➡](week-03-numpy.md)
