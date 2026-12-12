# LabLibrary

A Python library containing 10 Deep Learning lab programs. It allows you to access and display the source code of lab programs directly in Jupyter Notebook or VS Code.

## Installation Guide

### Step 1: Download the Library

**Method 1: Download ZIP (Recommended for beginners)**

1. Open the [LabLibrary GitHub Repository](https://github.com/dirtyprogrammer/LabLibrary).
2. Click the green **Code** button.
3. Select **Download ZIP**.
4. Extract the downloaded ZIP file.
5. Locate the extracted `LabLibrary` folder.

**Method 2: Clone using Git**

Open your terminal and run:

```bash
git clone https://github.com/dirtyprogrammer/LabLibrary.git
```

### Step 2: Install the Library

Open Jupyter Notebook and execute:

```python
%pip install -e "C:\path\to\LabLibrary"
```

**Important:** Replace `C:\path\to\LabLibrary` with the actual location of the extracted `LabLibrary` folder on your computer.

Alternatively, if your terminal is already inside the `LabLibrary` folder, run:

```bash
python -m pip install -e .
```

### Step 3: Import the Library

After installation, open Jupyter Notebook and run:

```python
import mylabs
```

### Step 4: Access Lab Programs

You can display the source code of any lab program using the following commands:

| Command | Description |
|---|---|
| `mylabs.labone()` | Displays Lab Program 1 |
| `mylabs.labtwo()` | Displays Lab Program 2 |
| `mylabs.labthree()` | Displays Lab Program 3 |
| `mylabs.labfour()` | Displays Lab Program 4 |
| `mylabs.labfive()` | Displays Lab Program 5 |
| `mylabs.labsix()` | Displays Lab Program 6 |
| `mylabs.labseven()` | Displays Lab Program 7 |
| `mylabs.labeight()` | Displays Lab Program 8 |
| `mylabs.labnine()` | Displays Lab Program 9 |
| `mylabs.labten()` | Displays Lab Program 10 |

**Example:**

```python
import mylabs

mylabs.labone()
```

The corresponding Python source code will be displayed in the notebook output.

### Requirements

- Python 3.x
- Jupyter Notebook (for notebook usage)
- VS Code (optional)

### Repository

GitHub: https://github.com/dirtyprogrammer/LabLibrary

### Author

dirtyprogrammer

