# Week 1: Tools and Python Basics

[⬅ Month 1 index](README.md) · [📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 2 ➡](week-02-core-python-and-oop.md)

> **Goal of this week:** set up a working computer for AI, then learn the first Python building blocks.
> **Time:** 10–14 hours · **Deliverable:** a GitHub repo with a notebook that prints a plot.

---

## 📑 Contents

1. [Why Python for AI](#1-why-python-for-ai)
2. [Install Python](#2-install-python)
3. [Command line basics](#3-command-line-basics)
4. [Virtual environments](#4-virtual-environments)
5. [VS Code](#5-vs-code)
6. [Jupyter Notebook](#6-jupyter-notebook)
7. [Git and GitHub](#7-git-and-github)
8. [Python basics](#8-python-basics)
9. [Docker overview](#9-docker-overview-aware-only)
10. [15 practice exercises](#10-fifteen-practice-exercises)
11. [Deliverable walkthrough](#11-deliverable-walkthrough)
12. [Common errors](#12-common-errors-and-fixes)
13. [Self-check](#13-self-check)

Tags used in these notes: 🔴 master it · 🟡 know how to use it · 🟢 just be aware.

---

## 1. Why Python for AI

Python is the language almost all AI libraries are written for (NumPy, pandas, scikit-learn, PyTorch, Hugging Face). It reads like English, so you spend time on ideas instead of syntax.

**How Python runs:** you write text in a `.py` file. The Python **interpreter** reads it line by line and does what it says.

```text
your code (.py)  →  Python interpreter  →  result on screen
```

---

## 2. Install Python

### Steps (Windows)

1. Go to <https://www.python.org/downloads/> and download the latest stable Python 3 installer.
2. Run it. **Tick "Add python.exe to PATH"** at the bottom of the first screen. This is the step beginners miss most often.
3. Click "Install Now".
4. Open a new terminal (Command Prompt or PowerShell) and check:

```bat
python --version
python -m pip --version
```

You should see something like `Python 3.12.x` and a pip version.

> 💡 **What is `pip`?** The tool that downloads libraries. `pip install numpy` means "fetch NumPy from the internet and add it to my Python".

### Live example: your first Python

Type `python` in the terminal to open the interactive shell (called the REPL):

```python
>>> 2 + 3
5
>>> print("Hello, AI")
Hello, AI
>>> exit()
```

Now create a file `hello.py`:

```python
print("Hello, AI")
```

Run it:

```bat
python hello.py
```

---

## 3. Command line basics 🟡

The terminal lets you control the computer by typing. You will use it every day.

| Task | Command Prompt (cmd) | PowerShell |
|---|---|---|
| Where am I? | `cd` | `pwd` |
| List files | `dir` | `ls` or `dir` |
| Go into a folder | `cd myfolder` | `cd myfolder` |
| Go up one folder | `cd ..` | `cd ..` |
| Make a folder | `mkdir myfolder` | `mkdir myfolder` |
| Show a file | `type file.txt` | `cat file.txt` |
| Delete a file | `del file.txt` | `del file.txt` |
| Clear screen | `cls` | `cls` |

### Live example

```bat
cd %USERPROFILE%\Documents
mkdir ai-learning
cd ai-learning
dir
```

Tip: press **Tab** to auto-complete folder names, and **↑** to repeat a previous command.

---

## 4. Virtual environments 🟡

### The problem

Project A needs `numpy 1.26`. Project B needs `numpy 2.0`. If both share one Python, they break each other.

### The solution

A **virtual environment** is a private copy of Python and its libraries for one project. Think of it as a separate toolbox per project.

### Create and use one (venv, built into Python)

```bat
cd ai-learning
python -m venv .venv
```

Activate it:

```bat
:: Command Prompt
.venv\Scripts\activate

:: PowerShell
.venv\Scripts\Activate.ps1
```

When active, your prompt shows `(.venv)`. If PowerShell blocks the script, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install libraries inside it:

```bat
python -m pip install --upgrade pip
pip install numpy pandas matplotlib seaborn jupyter
pip list
```

Save the list so others (and future you) can rebuild it:

```bat
pip freeze > requirements.txt
```

Rebuild from it later:

```bat
pip install -r requirements.txt
```

Leave the environment:

```bat
deactivate
```

### Alternatives (know they exist)

| Tool | Notes |
|---|---|
| 🟡 `venv` | Built in. Use this first. |
| 🟡 `uv` | Very fast. `pip install uv`, then `uv venv` and `uv pip install numpy`. |
| 🟢 `conda` | Common in data science. Manages Python versions and non-Python packages. |

> ✅ **Rule:** one virtual environment per project. Never install project libraries into the global Python.

---

## 5. VS Code 🟡

VS Code is a free code editor.

1. Install from <https://code.visualstudio.com/>.
2. Install these extensions (Extensions icon on the left, or `Ctrl+Shift+X`): **Python**, **Jupyter**, **Pylance**.
3. Open your project folder: **File → Open Folder**.
4. Pick the interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose the one inside `.venv`.
5. Run a file: open it and click the ▶ button, or run `python file.py` in the built-in terminal (`` Ctrl+` ``).

### Useful shortcuts

| Shortcut | What it does |
|---|---|
| `Ctrl+Shift+P` | Command palette (search any action) |
| `Ctrl+P` | Open a file by name |
| `Ctrl+/` | Comment or uncomment lines |
| `F5` | Run with the debugger |
| `` Ctrl+` `` | Open the terminal |

---

## 6. Jupyter Notebook 🟡

A notebook mixes **code**, **results**, and **notes** in one document. It is the standard tool for experiments in AI.

- A notebook is made of **cells**. A code cell runs Python. A markdown cell holds text.
- Run a cell with `Shift+Enter`.
- Variables stay in memory between cells, so run cells top to bottom.

### Start one

Option A, in VS Code: create a file named `week1.ipynb`, then choose the `.venv` kernel at the top right.

Option B, in the browser:

```bat
jupyter notebook
```

### Live example (cell by cell)

Cell 1:

```python
name = "Asha"
age = 25
```

Cell 2:

```python
print(f"{name} is {age} years old")
```

Output: `Asha is 25 years old`

### Google Colab and Kaggle 🟡

Free online notebooks with free GPUs. Go to <https://colab.research.google.com>, sign in, and click "New notebook". You will use these in the deep learning months. Nothing to install.

---

## 7. Git and GitHub 🟡

- **Git** is a tool on your computer that records snapshots of your project (a "history").
- **GitHub** is a website that stores your Git projects online.

### Why it matters

- Undo mistakes by going back to an earlier snapshot.
- Back up your work.
- Build a public portfolio that employers can see.

### One-time setup

```bat
git --version
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Install Git from <https://git-scm.com/> if `git --version` fails. Create a free account at <https://github.com>.

### The core loop

```text
edit files  →  git add  →  git commit  →  git push
(working)      (stage)     (snapshot)      (upload)
```

### Live example, step by step

1. On GitHub, click **New repository**, name it `ai-learning`, leave it empty, create.
2. In your terminal:

```bat
cd %USERPROFILE%\Documents\ai-learning
git init
git branch -M main
```

3. Create a `.gitignore` file so you do not upload junk:

```text
.venv/
__pycache__/
.ipynb_checkpoints/
*.pyc
.env
```

4. Save your first snapshot:

```bat
git add .
git commit -m "Initial commit: Week 1 setup"
```

5. Connect to GitHub and upload (replace the URL with yours):

```bat
git remote add origin https://github.com/YOUR-USERNAME/ai-learning.git
git push -u origin main
```

### Everyday commands

| Command | Meaning |
|---|---|
| `git status` | What changed? |
| `git add file.py` | Stage one file |
| `git add .` | Stage everything |
| `git commit -m "message"` | Save a snapshot with a note |
| `git log --oneline` | See the history |
| `git push` | Upload commits |
| `git pull` | Download new commits |
| `git switch -c new-idea` | Create and move to a new branch |
| `git switch main` | Go back to main |
| `git diff` | See exactly what changed |

> 💡 **Branch:** a separate line of work. You try an idea on a branch, and if it works you merge it back into `main`.

> ⚠️ **Never commit secrets** (passwords, API keys). Keep them in a `.env` file and list `.env` in `.gitignore`.

### Good commit messages

- ✅ `Add NumPy speed comparison notebook`
- ❌ `stuff`

---

## 8. Python basics 🔴

### 8.1 Variables

A variable is a **name** attached to a value.

```python
price = 250
name = "Notebook"
in_stock = True
```

Rules: use letters, digits, `_`. Cannot start with a digit. Names are case sensitive (`Price` ≠ `price`). Convention: `snake_case`.

### 8.2 Basic types

| Type | Example | Used for |
|---|---|---|
| `int` | `42` | whole numbers |
| `float` | `3.14` | decimals |
| `str` | `"hello"` | text |
| `bool` | `True`, `False` | yes/no |
| `NoneType` | `None` | "nothing here" |

```python
print(type(42))        # <class 'int'>
print(type(3.14))      # <class 'float'>
print(type("hi"))      # <class 'str'>
print(type(True))      # <class 'bool'>
```

Converting between types:

```python
int("7")        # 7
float("2.5")    # 2.5
str(100)        # "100"
bool(0)         # False  (0, "", None, empty list are all "falsy")
```

### 8.3 Operators

| Group | Operators | Example |
|---|---|---|
| Arithmetic | `+ - * / // % **` | `7 // 2 = 3`, `7 % 2 = 1`, `2 ** 3 = 8` |
| Comparison | `== != < > <= >=` | `5 > 3` → `True` |
| Logical | `and or not` | `age > 18 and has_id` |
| Assignment | `= += -= *= /=` | `x += 1` means `x = x + 1` |
| Membership | `in`, `not in` | `"a" in "cat"` → `True` |

Live example:

```python
total = 1000
discount = 0.1
final = total * (1 - discount)
print(final)          # 900.0
print(10 / 3)         # 3.3333333333333335
print(10 // 3)        # 3  (whole part)
print(10 % 3)         # 1  (remainder)
```

> 💡 **Why `0.1 + 0.2 != 0.3`:** computers store decimals in binary, so tiny rounding errors appear. This matters later in AI. Use `round()` or `math.isclose()` to compare floats.

### 8.4 Strings

```python
s = "Machine Learning"
print(len(s))              # 16
print(s.upper())           # MACHINE LEARNING
print(s.lower())           # machine learning
print(s.replace("Machine", "Deep"))   # Deep Learning
print(s.split(" "))        # ['Machine', 'Learning']
print(s[0])                # M   (first character)
print(s[-1])               # g   (last character)
print(s[0:7])              # Machine  (slice: start inclusive, end exclusive)
print("  hi  ".strip())     # hi
```

**f-strings** (the best way to put values inside text):

```python
name = "Asha"
score = 92.456
print(f"{name} scored {score:.1f}")     # Asha scored 92.5
```

### 8.5 Input and output

```python
name = input("Your name: ")
print("Hello,", name)
```

`input()` always gives you a **string**. Convert it for math:

```python
age = int(input("Your age: "))
print("Next year you will be", age + 1)
```

### 8.6 Conditionals

```python
score = 72

if score >= 90:
    grade = "A"
elif score >= 75:
    grade = "B"
elif score >= 60:
    grade = "C"
else:
    grade = "F"

print(grade)   # C
```

> ⚠️ **Indentation is part of the syntax.** Use 4 spaces. The indented lines belong to the `if` above them.

### 8.7 Loops

**`for` loop:** repeat for each item.

```python
for i in range(5):          # 0,1,2,3,4
    print(i)

for fruit in ["apple", "mango", "kiwi"]:
    print(fruit.upper())
```

`range(start, stop, step)`:

```python
list(range(2, 10, 2))   # [2, 4, 6, 8]
```

**`while` loop:** repeat while a condition is true.

```python
count = 3
while count > 0:
    print(count)
    count -= 1
print("Go!")
```

**`break` and `continue`:**

```python
for n in range(10):
    if n == 3:
        continue     # skip 3
    if n == 6:
        break        # stop the loop at 6
    print(n)         # prints 0 1 2 4 5
```

### 8.8 A first taste of lists (more in Week 2)

```python
marks = [80, 92, 67]
marks.append(75)
print(marks)            # [80, 92, 67, 75]
print(sum(marks) / len(marks))   # 78.5
```

### 8.9 Comments and good habits

```python
# This is a comment: explains WHY, not just WHAT
```

Use clear names (`total_price`, not `tp`), keep lines short, and run your code often.

---

## 9. Docker overview (🟢 aware only)

**Docker** packs your app and everything it needs into a **container** so it runs the same on any computer. "Works on my machine" stops being a problem.

You only need to know the idea this week. You will use it in Month 11.

```text
Image    = a recipe/blueprint of your app
Container = a running copy made from that image
```

---

## 10. Fifteen practice exercises

Create `exercises.py` (or a notebook) and solve these. Try before looking at hints.

| # | Task | Hint |
|---|---|---|
| 1 | Print your name and your city on two lines. | `print()` twice |
| 2 | Ask for two numbers and print their sum. | `int(input())` |
| 3 | Convert Celsius to Fahrenheit. `F = C * 9/5 + 32`. | arithmetic |
| 4 | Given a radius, print the area of a circle (use `3.14159`). | `**` |
| 5 | Check whether a number is even or odd. | `%` |
| 6 | Print the largest of three numbers without `max()`. | `if / elif` |
| 7 | Print numbers 1 to 20. | `range(1, 21)` |
| 8 | Print the sum of numbers 1 to 100. | loop with accumulator |
| 9 | Print the multiplication table of 7 up to 10. | f-string |
| 10 | Count the vowels in a word. | `for` and `in` |
| 11 | Reverse a string. | slicing `[::-1]` |
| 12 | Check whether a word is a palindrome. | compare with reverse |
| 13 | Print FizzBuzz for 1–30 (Fizz for multiples of 3, Buzz for 5, FizzBuzz for both). | check 15 first |
| 14 | Compute the average of a list of marks. | `sum / len` |
| 15 | Guessing game: computer picks a number 1–10, loop until the user guesses. | `import random`, `while` |

### Sample solutions

```python
# 3
c = float(input("Celsius: "))
print(f"{c * 9/5 + 32:.1f} F")

# 5
n = int(input("Number: "))
print("even" if n % 2 == 0 else "odd")

# 8
total = 0
for i in range(1, 101):
    total += i
print(total)            # 5050

# 10
word = "education"
count = 0
for ch in word:
    if ch in "aeiou":
        count += 1
print(count)            # 5

# 12
w = "level"
print(w == w[::-1])     # True

# 13
for n in range(1, 31):
    if n % 15 == 0:
        print("FizzBuzz")
    elif n % 3 == 0:
        print("Fizz")
    elif n % 5 == 0:
        print("Buzz")
    else:
        print(n)

# 15
import random
secret = random.randint(1, 10)
while True:
    guess = int(input("Guess 1-10: "))
    if guess == secret:
        print("Correct!")
        break
    print("Too low" if guess < secret else "Too high")
```

---

## 11. Deliverable walkthrough

**Goal:** a repo containing a notebook that prints a plot.

1. Activate your `.venv` and make sure `matplotlib` is installed.
2. Create `week1.ipynb` in VS Code.
3. Paste this into a cell and run it:

```python
import matplotlib.pyplot as plt

x = list(range(1, 11))
y = [n ** 2 for n in x]

plt.plot(x, y, marker="o")
plt.title("Squares of numbers 1 to 10")
plt.xlabel("n")
plt.ylabel("n squared")
plt.grid(True)
plt.show()
```

4. Add a markdown cell above it explaining in 2–3 sentences what the plot shows.
5. Commit and push:

```bat
git add .
git commit -m "Week 1: setup and first plot"
git push
```

6. Open your GitHub repo in the browser and confirm the notebook is visible.

---

## 12. Common errors and fixes

| Error message | Meaning | Fix |
|---|---|---|
| `'python' is not recognized` | Python not on PATH | Reinstall and tick "Add to PATH", then reopen the terminal |
| `ModuleNotFoundError: No module named 'numpy'` | Library not installed in this environment | Activate `.venv`, then `pip install numpy` |
| `IndentationError` | Wrong spaces | Use 4 spaces consistently |
| `SyntaxError: invalid syntax` | Typo (missing `:` or quote) | Read the line the error points to |
| `NameError: name 'x' is not defined` | Used a variable before creating it | Run the cell that creates it first |
| `TypeError: can only concatenate str...` | Mixed text and number | Use an f-string or `str()` |
| `ValueError: invalid literal for int()` | Tried `int("abc")` | Validate input |
| Notebook uses the wrong Python | Wrong kernel | Select the `.venv` kernel at the top right |

**How to read an error:** look at the **last line** first. It names the problem. The lines above show where it happened.

---

## 13. Self-check

You are done with Week 1 when you can do all of these without help:

- [ ] Run `python --version` and see a version number.
- [ ] Create, activate, and deactivate a virtual environment.
- [ ] Install a library with `pip` and save `requirements.txt`.
- [ ] Open a notebook in VS Code, pick the right kernel, and run cells.
- [ ] Commit and push a project to GitHub.
- [ ] Explain the difference between `int`, `float`, `str`, and `bool`.
- [ ] Write an `if/elif/else` and a `for` loop from memory.
- [ ] Solve at least 12 of the 15 exercises.

### Quick quiz

1. What does `7 // 2` give? **3**
2. What type does `input()` return? **str**
3. What does `"hello"[1:3]` give? **"el"**
4. Why use a virtual environment? **Separate libraries per project.**
5. What does `git commit` do? **Saves a local snapshot of staged changes.**

[⬅ Month 1 index](README.md) · [Next: Week 2 ➡](week-02-core-python-and-oop.md)
