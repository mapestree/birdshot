"""Deterministic, microsecond-verifiable micro-tasks for App 1 Best-of-N crossover & Muse 1.5 baseline.

Four task families (40 tasks each = 160 tasks total, fixed seed=20261226):
1. `arith`  — 4-digit arithmetic, integer div/mod, and 1-var integer linear equations.
2. `regex`  — Python regex synthesis verified on held-out positive & negative string suites.
3. `sql`    — SQLite SELECT query synthesis verified on in-memory databases against reference SQL.
4. `python` — Short Python micro-functions verified against deterministic unit assertions.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
import subprocess
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VerifiableTask:
    id: str
    family: str  # "arith" | "regex" | "sql" | "python"
    prompt: str
    spec: dict[str, Any]


# =============================================================================
# 1. Arithmetic & Linear Algebra (40 deterministic tasks)
# =============================================================================

def build_arith_tasks(seed: int = 20261226) -> list[VerifiableTask]:
    rng = random.Random(seed)
    tasks: list[VerifiableTask] = []

    # 10 x 4-digit addition
    for i in range(10):
        a = rng.randint(1000, 9999)
        b = rng.randint(1000, 9999)
        ans = a + b
        tasks.append(VerifiableTask(
            id=f"arith_{len(tasks):02d}",
            family="arith",
            prompt=f"Compute the exact integer value of {a} + {b}. Put only the final integer inside <answer>...</answer>.",
            spec={"expr": f"{a} + {b}", "answer": ans},
        ))

    # 10 x 4-digit subtraction
    for i in range(10):
        a = rng.randint(2000, 9999)
        b = rng.randint(1000, 9999)
        ans = a - b
        tasks.append(VerifiableTask(
            id=f"arith_{len(tasks):02d}",
            family="arith",
            prompt=f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>.",
            spec={"expr": f"{a} - {b}", "answer": ans},
        ))

    # 10 x 3-digit x 2-digit or 3-digit multiplication
    for i in range(10):
        a = rng.randint(120, 999)
        b = rng.randint(12, 99) if i < 5 else rng.randint(101, 499)
        ans = a * b
        tasks.append(VerifiableTask(
            id=f"arith_{len(tasks):02d}",
            family="arith",
            prompt=f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>.",
            spec={"expr": f"{a} * {b}", "answer": ans},
        ))

    # 5 x integer remainder (mod)
    for i in range(5):
        a = rng.randint(1000, 9999)
        b = rng.randint(13, 97)
        ans = a % b
        tasks.append(VerifiableTask(
            id=f"arith_{len(tasks):02d}",
            family="arith",
            prompt=f"Compute the exact remainder when {a} is divided by {b} (i.e., {a} mod {b}). Put only the final integer inside <answer>...</answer>.",
            spec={"expr": f"{a} % {b}", "answer": ans},
        ))

    # 5 x linear equation a*x + b = c
    for i in range(5):
        a = rng.randint(3, 19)
        x = rng.randint(-45, 85)
        b = rng.randint(-90, 90)
        c = a * x + b
        sign = "+" if b >= 0 else "-"
        tasks.append(VerifiableTask(
            id=f"arith_{len(tasks):02d}",
            family="arith",
            prompt=f"Solve for the integer x: {a}x {sign} {abs(b)} = {c}. Put only the final integer inside <answer>...</answer>.",
            spec={"expr": f"{a}x {sign} {abs(b)} = {c}", "answer": x},
        ))

    assert len(tasks) == 40
    return tasks


def extract_answer_tag(text: str, tag: str = "answer") -> str | None:
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return None


def verify_arith(task: VerifiableTask, response: str) -> tuple[bool, str]:
    expected = int(task.spec["answer"])
    tagged = extract_answer_tag(response, "answer")
    candidate = tagged if tagged is not None else response
    # Strip commas inside numbers (e.g. "12,220" -> "12220")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", candidate)
    nums = re.findall(r"-?\d+", cleaned)
    if not nums:
        return False, "no integer found"
    try:
        got = int(nums[-1])
    except ValueError:
        return False, f"parse error: {nums[-1]}"
    return (got == expected), f"got={got} expected={expected}"


# =============================================================================
# 2. Python Regex Synthesis (40 deterministic tasks)
# =============================================================================

_REGEX_SPECS: list[tuple[str, list[str], list[str]]] = [
    ("Match an integer consisting of 1 to 4 ASCII digits (no sign).", ["0", "7", "42", "999", "1234"], ["", "-5", "12345", "12a", " 42"]),
    ("Match a signed or unsigned integer (optional leading + or -, followed by one or more ASCII digits).", ["0", "42", "-17", "+99", "100000"], ["", "+", "-", "--5", "3.14", "12a"]),
    ("Match a 6-digit hexadecimal color code starting with '#' (case-insensitive).", ["#000000", "#FFFFFF", "#a1b2c3", "#DeAdBe"], ["#fff", "000000", "#12345g", "#1234567", ""]),
    ("Match a 3-digit or 6-digit hexadecimal color code starting with '#' (case-insensitive).", ["#fff", "#ABC", "#00ff88", "#123456"], ["#12", "#1234", "#12345", "#ggg", "ffffff"]),
    ("Match a lowercase snake_case identifier starting with a lowercase letter, containing lowercase letters, digits, or single underscores (no leading/trailing/consecutive underscores).", ["a", "foo_bar", "user_id_2", "x1_y2_z3"], ["", "_foo", "foo_", "foo__bar", "Foo_bar", "2abc"]),
    ("Match a date in YYYY-MM-DD format where YYYY is 4 digits, MM is 01-12, and DD is 01-31.", ["2026-12-26", "1999-01-01", "2000-02-29", "2024-11-30"], ["2026-00-10", "2026-13-01", "2026-05-00", "2026-05-32", "26-12-26", "2026/12/26"]),
    ("Match a 24-hour time in HH:MM format (00:00 to 23:59).", ["00:00", "09:05", "12:30", "23:59"], ["24:00", "12:60", "9:05", "25:10", "12:5"]),
    ("Match a US phone number in the exact format XXX-XXX-XXXX where X is an ASCII digit.", ["555-123-4567", "000-000-0000", "800-555-0199"], ["5551234567", "(555) 123-4567", "55-123-4567", "555-123-456a"]),
    ("Match a binary string of length at least 1 containing only '0' and '1' that ends with '0' (even binary integer).", ["0", "10", "110", "101010"], ["", "1", "101", "20", "0101"]),
    ("Match a binary string of length at least 1 containing only '0' and '1' with NO consecutive '11'.", ["0", "1", "10", "01010", "100101"], ["", "11", "0110", "111", "10110", "2"]),
    ("Match an email-like address: 1+ word/dot/plus/hyphen chars, '@', 1+ lowercase letters/digits/hyphens, '.', then 2 to 4 lowercase letters.", ["alice@example.com", "bob.smith+tag@sub-domain.org", "u_1@a.io"], ["@example.com", "alice@.com", "alice@example.c", "alice@example.toolong", "alice@EXAMPLE.COM", "alice example@a.com"]),
    ("Match a semantic version string MAJOR.MINOR.PATCH where each component is a non-negative integer without leading zeros (except '0' itself).", ["0.0.0", "1.0.2", "12.34.567", "0.10.0"], ["01.0.0", "1.02.0", "1.2", "1.2.3.4", "v1.2.3", "1.2.3-beta"]),
    ("Match a single valid IPv4 octet (an integer from 0 to 255 with no leading zeros except '0').", ["0", "5", "99", "192", "255"], ["256", "999", "01", "00", "-1", ""]),
    ("Match a MAC address of 6 colon-separated pairs of uppercase hex digits (e.g., AA:BB:CC:11:22:33).", ["00:1A:2B:3C:4D:5E", "FF:FF:FF:FF:FF:FF", "12:34:56:78:90:AB"], ["00:1a:2b:3c:4d:5e", "00-1A-2B-3C-4D-5E", "00:1A:2B:3C:4D", "00:1A:2B:3C:4D:5E:6F", "GG:1A:2B:3C:4D:5E"]),
    ("Match a string of lowercase ASCII letters that starts and ends with a vowel (a, e, i, o, u), length >= 2.", ["aa", "apple", "orange", "igloo", "echo"], ["a", "e", "cat", "area51", "Apple", "banana"]),
    ("Match a string containing only ASCII letters (upper or lower) with length between 3 and 8 inclusive.", ["abc", "Hello", "abcdefgh", "XYZ"], ["ab", "abcdefghi", "abc1", "a b c", ""]),
    ("Match a US ZIP code: either 5 digits (XXXXX) or 5 digits followed by a hyphen and 4 digits (XXXXX-XXXX).", ["12345", "00501", "90210-1234", "10001-0000"], ["1234", "123456", "12345-", "12345-123", "12345-12345", "abcde"]),
    ("Match a Python-style single-quoted string literal with NO embedded single quotes or newlines.", ["''", "'hello'", "'a b 123!'"], ["hello", "'unclosed", "'a'b'", "'line1\nline2'", "\"double\""]),
    ("Match a positive decimal number with a required decimal point and at least one digit on both sides (no sign).", ["0.0", "3.14", "100.25", "0.001"], ["3", ".5", "5.", "-3.14", "+3.14", "1.2.3"]),
    ("Match a dollar amount starting with '$' followed by 1+ digits (no commas) and optional '.CC' (exactly 2 cent digits).", ["$0", "$42", "$100.00", "$9.95"], ["42", "$", "$9.5", "$9.999", "$-5", "$1,000"]),
    ("Match an uppercase ticker symbol of 1 to 5 uppercase ASCII letters, optionally followed by '.' and 1 uppercase letter.", ["A", "AAPL", "GOOGL", "BRK.B", "BF.A"], ["aapl", "TOOLONG", "BRK.", "BRK.BB", "AA1", ".A"]),
    ("Match an HTTP or HTTPS URL starting with 'http://' or 'https://' followed by a domain of lowercase letters/digits/dots/hyphens and optional path with no spaces.", ["http://example.com", "https://sub.domain.org/path/to/file", "https://a-b.io/123"], ["ftp://example.com", "example.com", "http://", "https://bad host.com", "HTTP://example.com"]),
    ("Match a string of balanced-length 'a's followed by 'b's: one or more 'a's followed by two or more 'b's.", ["abb", "aaabbb", "abbbb"], ["ab", "bb", "aaa", "aba", "bbaa"]),
    ("Match a string consisting exclusively of repeated 'ab' pairs (at least one pair: ab, abab, ababab, ...).", ["ab", "abab", "ababab"], ["", "a", "aba", "ba", "aabb", "abc"]),
    ("Match a Git commit short SHA: 7 to 40 lowercase hexadecimal characters.", ["3fbd963", "0123456789abcdef", "a" * 40], ["3fbd96", "3FBD963", "3fbd96g", "a" * 41, ""]),
    ("Match a CSV row of exactly 3 non-empty fields containing only letters/digits, separated by commas (no spaces).", ["a,b,c", "foo,123,bar9", "1,2,3"], ["a,b", "a,b,c,d", "a,,c", "a, b, c", ",a,b"]),
    ("Match a hashtag starting with '#' followed by 1 to 20 letters, digits, or underscores, starting with a letter.", ["#python", "#AI_2026", "#a", "#HelloWorld123"], ["#", "#123", "#_abc", "python", "#a b", "#" + "a" * 21]),
    ("Match a license plate with 3 uppercase ASCII letters, a hyphen, and 3 ASCII digits (e.g., ABC-123).", ["ABC-123", "XYZ-000", "QWE-987"], ["abc-123", "AB-123", "ABCD-123", "ABC123", "ABC-12"]),
    ("Match an integer divisible by 5 (unsigned, no leading zeros except '0' itself).", ["0", "5", "10", "125", "9080"], ["", "1", "12", "05", "00", "-5"]),
    ("Match a string of ASCII digits whose length is even (2, 4, 6, ...; non-empty).", ["00", "12", "1234", "987654"], ["", "1", "123", "12345", "12a4"]),
    ("Match an HTML opening tag like <div> or <h1 class=\"x\"> simplified: '<' + 1..10 lowercase letters + '>'.", ["<a>", "<div>", "<section>", "<blockquote"[:11] + ">"], ["<>", "<DIV>", "</div>", "<div >", "<123>", "<abcdefghijk>"]),
    ("Match a filename ending in '.py', '.cu', or '.md' where the stem has 1+ letters, digits, underscores, or hyphens.", ["train.py", "kernel_v4.cu", "PROJECT.md", "a-1.py"], [".py", "train.pyc", "train.txt", "a/b.py", "train py.py"]),
    ("Match a string with ONLY lowercase consonants (a-z excluding a,e,i,o,u), length >= 1.", ["b", "rhythm", "xyz", "bcdfg"], ["", "a", "cat", "BCD", "b1c"]),
    ("Match a Roman numeral between 1 and 9 inclusive (I, II, III, IV, V, VI, VII, VIII, IX).", ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"], ["", "X", "IIII", "VV", "i", "IIV", "XI"]),
    ("Match a Markdown ATX heading line: 1 to 6 '#' characters, a single space, then 1+ non-newline characters.", ["# Title", "### Section 2", "###### Deep"], ["#NoSpace", "####### Seven", "# ", "##", "Title"]),
    ("Match an IPv6-style 4-hex-digit group repeated twice with a colon: XXXX:XXXX (lowercase or uppercase hex).", ["0000:ffff", "2001:0db8", "ABCD:1234"], ["2001:db8", "2001:0db8:0000", "2001-0db8", "gggg:1234"]),
    ("Match a string of lowercase letters that contains the substring 'cat' somewhere inside it.", ["cat", "scatter", "concatenate", "bobcat"], ["ca", "at", "c_a_t", "CAT", "dog", "123cat"]),
    ("Match a string of lowercase letters that does NOT contain the letter 'e'.", ["a", "dog", "rhythm", "python", "box"], ["", "e", "cat_e", "tree", "hello", "Dog"]),
    ("Match a key=value pair where key is 1+ lowercase letters/underscores and value is 1+ digits.", ["x=1", "batch_size=64", "lr_step=1000"], ["x=", "=1", "X=1", "x=abc", "x = 1", "1=2"]),
    ("Match a bracketed list of 1 or more unsigned integers separated by ', ' (e.g., [1], [1, 2, 30]).", ["[0]", "[1, 2]", "[10, 20, 300]"], ["[]", "[1,2]", "[1, ]", "[, 1]", "[a]", "1, 2"]),
]
assert len(_REGEX_SPECS) == 40


def build_regex_tasks() -> list[VerifiableTask]:
    tasks: list[VerifiableTask] = []
    for i, (desc, pos, neg) in enumerate(_REGEX_SPECS):
        ex_pos = pos[:2]
        ex_neg = neg[:2]
        prompt = (
            f"Write a Python regular expression for re.fullmatch that satisfies:\n"
            f"{desc}\n"
            f"Examples that MUST match: {ex_pos}\n"
            f"Examples that MUST NOT match: {ex_neg}\n"
            f"Put ONLY the raw regex pattern inside <regex>...</regex> (no quotes or slashes)."
        )
        tasks.append(VerifiableTask(
            id=f"regex_{i:02d}",
            family="regex",
            prompt=prompt,
            spec={"description": desc, "positive": pos, "negative": neg},
        ))
    return tasks


def verify_regex(task: VerifiableTask, response: str) -> tuple[bool, str]:
    pat = extract_answer_tag(response, "regex")
    if pat is None:
        m = re.findall(r"```(?:regex|re|text|python)?\n(.*?)```", response, flags=re.DOTALL)
        if m:
            pat = m[-1].strip()
    if not pat:
        return False, "no <regex> found"
    if len(pat) > 500:
        return False, "pattern too long"
    # Strip surrounding backticks if model wrapped pattern inside tag
    if len(pat) >= 2 and pat[0] == "`" and pat[-1] == "`":
        pat = pat[1:-1]
    if re.search(r"\{\d{4,}", pat):
        return False, "excessive quantifier"
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rx = re.compile(pat)
    except Exception as e:
        return False, f"compile error: {e}"
    for s in task.spec["positive"]:
        if rx.fullmatch(s) is None:
            return False, f"failed to match positive {s!r}"
    for s in task.spec["negative"]:
        if rx.fullmatch(s) is not None:
            return False, f"falsely matched negative {s!r}"
    return True, "ok"


# =============================================================================
# 3. SQLite Query Synthesis (40 deterministic tasks across 4 schemas)
# =============================================================================

_SQL_SCHEMAS: dict[str, str] = {
    "store": """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, tier TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT, order_year INTEGER);
        INSERT INTO customers VALUES
          (1, 'Alice', 'NYC', 'gold'), (2, 'Bob', 'Boston', 'silver'),
          (3, 'Cara', 'NYC', 'gold'), (4, 'Dan', 'Austin', 'bronze'),
          (5, 'Eve', 'Boston', 'gold'), (6, 'Frank', 'Austin', 'silver');
        INSERT INTO orders VALUES
          (101, 1, 120.0, 'paid', 2025), (102, 1, 80.0, 'paid', 2026),
          (103, 2, 50.0, 'refunded', 2025), (104, 2, 200.0, 'paid', 2026),
          (105, 3, 310.0, 'paid', 2026), (106, 4, 45.0, 'paid', 2025),
          (107, 5, 150.0, 'paid', 2025), (108, 5, 175.0, 'cancelled', 2026),
          (109, 1, 60.0, 'refunded', 2026), (110, 3, 90.0, 'paid', 2025);
    """,
    "school": """
        CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, major TEXT, gpa REAL);
        CREATE TABLE enrollments (student_id INTEGER, course TEXT, score INTEGER);
        INSERT INTO students VALUES
          (1, 'Liam', 'CS', 3.9), (2, 'Mia', 'Math', 3.7),
          (3, 'Noah', 'CS', 3.2), (4, 'Olivia', 'Physics', 3.8),
          (5, 'Ava', 'Math', 3.5), (6, 'Ethan', 'CS', 2.9);
        INSERT INTO enrollments VALUES
          (1, 'Algorithms', 95), (1, 'LinearAlg', 91),
          (2, 'LinearAlg', 94), (2, 'Topology', 88),
          (3, 'Algorithms', 78), (3, 'Systems', 82),
          (4, 'Quantum', 92), (4, 'LinearAlg', 85),
          (5, 'Topology', 81), (6, 'Systems', 70);
    """,
    "hr": """
        CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT, budget INTEGER);
        CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, salary INTEGER, hire_year INTEGER);
        INSERT INTO departments VALUES
          (1, 'Engineering', 500000), (2, 'Research', 350000), (3, 'Sales', 200000), (4, 'Legal', 150000);
        INSERT INTO employees VALUES
          (1, 'Grace', 1, 180000, 2021), (2, 'Alan', 1, 165000, 2022),
          (3, 'Ada', 2, 190000, 2020), (4, 'Ken', 2, 155000, 2023),
          (5, 'Sam', 3, 110000, 2022), (6, 'Pat', 3, 125000, 2021),
          (7, 'Lin', 1, 170000, 2024);
    """,
    "library": """
        CREATE TABLE books (id INTEGER PRIMARY KEY, title TEXT, author TEXT, year INTEGER, genre TEXT);
        CREATE TABLE loans (id INTEGER PRIMARY KEY, book_id INTEGER, borrower TEXT, days_out INTEGER, returned INTEGER);
        INSERT INTO books VALUES
          (1, 'Dune', 'Herbert', 1965, 'scifi'), (2, 'Foundation', 'Asimov', 1951, 'scifi'),
          (3, 'Sapiens', 'Harari', 2011, 'history'), (4, '1984', 'Orwell', 1949, 'fiction'),
          (5, 'Neuromancer', 'Gibson', 1984, 'scifi'), (6, 'Clean Code', 'Martin', 2008, 'tech');
        INSERT INTO loans VALUES
          (1, 1, 'Zoe', 14, 1), (2, 1, 'Max', 21, 0),
          (3, 2, 'Zoe', 7, 1), (4, 3, 'Kai', 30, 0),
          (5, 4, 'Max', 10, 1), (6, 5, 'Zoe', 12, 1), (7, 2, 'Kai', 18, 1);
    """,
}

_SQL_QUESTIONS: list[tuple[str, str, str, bool]] = [
    # (schema_key, question, reference_sql, ordered)
    ("store", "Return the names of all customers in city 'NYC', sorted alphabetically.", "SELECT name FROM customers WHERE city = 'NYC' ORDER BY name ASC;", True),
    ("store", "Return the total number of orders with status 'paid'.", "SELECT COUNT(*) FROM orders WHERE status = 'paid';", False),
    ("store", "Return the sum of amount for all 'paid' orders in 2026.", "SELECT SUM(amount) FROM orders WHERE status = 'paid' AND order_year = 2026;", False),
    ("store", "Return (tier, COUNT(*)) for each customer tier, ordered by tier alphabetically.", "SELECT tier, COUNT(*) FROM customers GROUP BY tier ORDER BY tier ASC;", True),
    ("store", "Return customer names who have at least one 'refunded' order, sorted alphabetically (distinct).", "SELECT DISTINCT c.name FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.status = 'refunded' ORDER BY c.name ASC;", True),
    ("store", "Return (customer name, total paid amount) for customers with total paid amount > 150, ordered by total descending then customer name ascending.", "SELECT c.name, SUM(o.amount) AS tot FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.status = 'paid' GROUP BY c.id HAVING tot > 150 ORDER BY tot DESC, c.name ASC;", True),
    ("store", "Return names of customers who have ZERO orders in the orders table, sorted alphabetically.", "SELECT c.name FROM customers c LEFT JOIN orders o ON c.id = o.customer_id WHERE o.id IS NULL ORDER BY c.name ASC;", True),
    ("store", "Return (order_year, COUNT(*)) for all 'paid' orders grouped by order_year, ordered by order_year ascending.", "SELECT order_year, COUNT(*) FROM orders WHERE status = 'paid' GROUP BY order_year ORDER BY order_year ASC;", True),
    ("store", "Return the single highest order amount across all orders.", "SELECT MAX(amount) FROM orders;", False),
    ("store", "Return (city, SUM(o.amount)) for 'paid' orders by customer city, ordered by city ascending.", "SELECT c.city, SUM(o.amount) FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.status = 'paid' GROUP BY c.city ORDER BY c.city ASC;", True),

    ("school", "Return the names of all 'CS' major students with gpa >= 3.0, ordered by gpa descending.", "SELECT name FROM students WHERE major = 'CS' AND gpa >= 3.0 ORDER BY gpa DESC;", True),
    ("school", "Return (major, COUNT(*)) for each major, ordered by major ascending.", "SELECT major, COUNT(*) FROM students GROUP BY major ORDER BY major ASC;", True),
    ("school", "Return the average score across all enrollments in course 'LinearAlg'.", "SELECT AVG(score) FROM enrollments WHERE course = 'LinearAlg';", False),
    ("school", "Return (course, MAX(score)) for each course, ordered by course alphabetically.", "SELECT course, MAX(score) FROM enrollments GROUP BY course ORDER BY course ASC;", True),
    ("school", "Return names of students who scored >= 90 in any course (distinct), ordered alphabetically.", "SELECT DISTINCT s.name FROM students s JOIN enrollments e ON s.id = e.student_id WHERE e.score >= 90 ORDER BY s.name ASC;", True),
    ("school", "Return (student name, AVG(score)) for each student, ordered by AVG(score) descending.", "SELECT s.name, AVG(e.score) AS avg_s FROM students s JOIN enrollments e ON s.id = e.student_id GROUP BY s.id ORDER BY avg_s DESC;", True),
    ("school", "Return the name of the student with the highest GPA.", "SELECT name FROM students ORDER BY gpa DESC LIMIT 1;", True),
    ("school", "Return distinct courses taken by 'CS' major students, ordered alphabetically.", "SELECT DISTINCT e.course FROM enrollments e JOIN students s ON s.id = e.student_id WHERE s.major = 'CS' ORDER BY e.course ASC;", True),
    ("school", "Return (major, MAX(gpa)) for majors having at least 2 students, ordered by major ascending.", "SELECT major, MAX(gpa) FROM students GROUP BY major HAVING COUNT(*) >= 2 ORDER BY major ASC;", True),
    ("school", "Return count of enrollments with score strictly below 80.", "SELECT COUNT(*) FROM enrollments WHERE score < 80;", False),

    ("hr", "Return names of employees hired in 2022 or later, ordered alphabetically.", "SELECT name FROM employees WHERE hire_year >= 2022 ORDER BY name ASC;", True),
    ("hr", "Return (department name, COUNT(employees)) including departments with 0 employees, ordered by department name ascending.", "SELECT d.name, COUNT(e.id) FROM departments d LEFT JOIN employees e ON d.id = e.dept_id GROUP BY d.id ORDER BY d.name ASC;", True),
    ("hr", "Return (department name, SUM(salary)) for departments that have at least one employee, ordered by SUM(salary) descending.", "SELECT d.name, SUM(e.salary) AS tot FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id ORDER BY tot DESC;", True),
    ("hr", "Return names of departments with NO employees.", "SELECT d.name FROM departments d LEFT JOIN employees e ON d.id = e.dept_id WHERE e.id IS NULL;", False),
    ("hr", "Return the name and salary of the highest-paid employee.", "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 1;", True),
    ("hr", "Return names of employees earning strictly more than the company-wide average salary, ordered by salary descending.", "SELECT name FROM employees WHERE salary > (SELECT AVG(salary) FROM employees) ORDER BY salary DESC;", True),
    ("hr", "Return (department name, AVG(salary)) for departments whose average salary exceeds 160000, ordered by department name ascending.", "SELECT d.name, AVG(e.salary) AS avg_sal FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id HAVING avg_sal > 160000 ORDER BY d.name ASC;", True),
    ("hr", "Return the total payroll (SUM of salary) for the 'Engineering' department.", "SELECT SUM(e.salary) FROM employees e JOIN departments d ON d.id = e.dept_id WHERE d.name = 'Engineering';", False),
    ("hr", "Return names of employees in 'Research' or 'Sales', ordered by hire_year ascending then name ascending.", "SELECT e.name FROM employees e JOIN departments d ON d.id = e.dept_id WHERE d.name IN ('Research', 'Sales') ORDER BY e.hire_year ASC, e.name ASC;", True),
    ("hr", "Return the difference between the maximum and minimum employee salary.", "SELECT MAX(salary) - MIN(salary) FROM employees;", False),

    ("library", "Return titles of all 'scifi' books published before 1980, ordered by year ascending.", "SELECT title FROM books WHERE genre = 'scifi' AND year < 1980 ORDER BY year ASC;", True),
    ("library", "Return titles of books that currently have an unreturned loan (returned = 0), ordered alphabetically.", "SELECT DISTINCT b.title FROM books b JOIN loans l ON b.id = l.book_id WHERE l.returned = 0 ORDER BY b.title ASC;", True),
    ("library", "Return (borrower, COUNT(*)) for each borrower, ordered by COUNT(*) descending then borrower ascending.", "SELECT borrower, COUNT(*) AS cnt FROM loans GROUP BY borrower ORDER BY cnt DESC, borrower ASC;", True),
    ("library", "Return titles of books that have NEVER been loaned, ordered alphabetically.", "SELECT b.title FROM books b LEFT JOIN loans l ON b.id = l.book_id WHERE l.id IS NULL ORDER BY b.title ASC;", True),
    ("library", "Return the average days_out for returned loans (returned = 1).", "SELECT AVG(days_out) FROM loans WHERE returned = 1;", False),
    ("library", "Return (genre, COUNT(*)) of books per genre, ordered by genre ascending.", "SELECT genre, COUNT(*) FROM books GROUP BY genre ORDER BY genre ASC;", True),
    ("library", "Return distinct borrowers who have borrowed at least one 'scifi' book, ordered alphabetically.", "SELECT DISTINCT l.borrower FROM loans l JOIN books b ON b.id = l.book_id WHERE b.genre = 'scifi' ORDER BY l.borrower ASC;", True),
    ("library", "Return (book title, COUNT(loans)) for books loaned at least twice, ordered by title ascending.", "SELECT b.title, COUNT(l.id) AS cnt FROM books b JOIN loans l ON b.id = l.book_id GROUP BY b.id HAVING cnt >= 2 ORDER BY b.title ASC;", True),
    ("library", "Return the borrower and book title of the single loan with the largest days_out.", "SELECT l.borrower, b.title FROM loans l JOIN books b ON b.id = l.book_id ORDER BY l.days_out DESC LIMIT 1;", True),
    ("library", "Return total number of loans made by 'Zoe' that have been returned.", "SELECT COUNT(*) FROM loans WHERE borrower = 'Zoe' AND returned = 1;", False),
]
assert len(_SQL_QUESTIONS) == 40


def _schema_ddl_only(sql_script: str) -> str:
    return "\n".join(ln.strip() for ln in sql_script.splitlines() if ln.strip().upper().startswith("CREATE TABLE"))


def build_sql_tasks() -> list[VerifiableTask]:
    tasks: list[VerifiableTask] = []
    for i, (skey, question, ref_sql, ordered) in enumerate(_SQL_QUESTIONS):
        ddl = _schema_ddl_only(_SQL_SCHEMAS[skey])
        prompt = (
            f"Given this SQLite schema:\n{ddl}\n\n"
            f"Write a single SQLite SELECT query to answer:\n{question}\n"
            f"Put ONLY the SQL query inside <sql>...</sql>."
        )
        tasks.append(VerifiableTask(
            id=f"sql_{i:02d}",
            family="sql",
            prompt=prompt,
            spec={"schema": skey, "ref_sql": ref_sql, "ordered": ordered},
        ))
    return tasks


def _norm_sql_cell(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    return v


def _exec_readonly_sqlite(schema_sql: str, query: str) -> list[tuple]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)

        def authorizer(action, arg1, arg2, db_name, trigger_name):
            allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
            return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

        conn.set_authorizer(authorizer)
        cur = conn.execute(query)
        rows = cur.fetchall()
        return [tuple(_norm_sql_cell(c) for c in r) for r in rows]
    finally:
        conn.close()


def verify_sql(task: VerifiableTask, response: str) -> tuple[bool, str]:
    q = extract_answer_tag(response, "sql")
    if q is None:
        m = re.findall(r"```(?:sql)?\n(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
        if m:
            q = m[-1].strip()
    if not q:
        return False, "no <sql> found"
    schema_sql = _SQL_SCHEMAS[task.spec["schema"]]
    ref_rows = _exec_readonly_sqlite(schema_sql, task.spec["ref_sql"])
    try:
        got_rows = _exec_readonly_sqlite(schema_sql, q)
    except Exception as e:
        return False, f"sql error: {e}"
    if task.spec["ordered"]:
        ok = got_rows == ref_rows
    else:
        ok = sorted(got_rows, key=str) == sorted(ref_rows, key=str)
    return ok, ("ok" if ok else f"got={got_rows[:5]} expected={ref_rows[:5]}")


# =============================================================================
# 4. Short Python Micro-Functions (40 deterministic tasks)
# =============================================================================

_PYTHON_SPECS: list[tuple[str, str, str]] = [
    ("is_palindrome", "def is_palindrome(s: str) -> bool:\n    '''Return True if s reads the same forwards and backwards, ignoring case and non-alphanumeric chars.'''",
     "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True\nassert is_palindrome('0P') is False"),
    ("run_length_encode", "def run_length_encode(s: str) -> str:\n    '''Encode consecutive identical chars as char+count (e.g. 'aaabbc' -> 'a3b2c1', '' -> '').'''",
     "assert run_length_encode('') == ''\nassert run_length_encode('a') == 'a1'\nassert run_length_encode('aaabbc') == 'a3b2c1'\nassert run_length_encode('abba') == 'a1b2a1'"),
    ("is_balanced", "def is_balanced(s: str) -> bool:\n    '''Return True if brackets (), [], {} in s are properly balanced (ignore other chars).'''",
     "assert is_balanced('([{}])') is True\nassert is_balanced('([)]') is False\nassert is_balanced('a(b[c]d)e') is True\nassert is_balanced('(((') is False\nassert is_balanced('') is True"),
    ("second_largest", "def second_largest(nums: list[int]) -> int | None:\n    '''Return the second largest distinct integer in nums, or None if fewer than 2 distinct values exist.'''",
     "assert second_largest([3, 1, 4, 4, 2]) == 3\nassert second_largest([5, 5, 5]) is None\nassert second_largest([]) is None\nassert second_largest([-10, -2, -5]) == -5"),
    ("flatten", "def flatten(nested: list) -> list:\n    '''Recursively flatten an arbitrarily nested list of elements.'''",
     "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []\nassert flatten([[[7]]]) == [7]"),
    ("merge_intervals", "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    '''Merge all overlapping closed intervals [start, end] and return sorted by start.'''",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5,6],[1,2],[2,5]]) == [[1,6]]"),
    ("roman_to_int", "def roman_to_int(s: str) -> int:\n    '''Convert a valid uppercase Roman numeral (1..3999) to an integer.'''",
     "assert roman_to_int('III') == 3\nassert roman_to_int('IV') == 4\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994"),
    ("int_to_roman", "def int_to_roman(n: int) -> str:\n    '''Convert an integer (1..3999) to a standard uppercase Roman numeral.'''",
     "assert int_to_roman(4) == 'IV'\nassert int_to_roman(58) == 'LVIII'\nassert int_to_roman(1994) == 'MCMXCIV'\nassert int_to_roman(9) == 'IX'"),
    ("two_sum_indices", "def two_sum_indices(nums: list[int], target: int) -> tuple[int, int] | None:\n    '''Return (i, j) with i < j such that nums[i] + nums[j] == target, or None.'''",
     "assert two_sum_indices([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum_indices([3, 2, 4], 6) == (1, 2)\nassert two_sum_indices([3, 3], 6) == (0, 1)\nassert two_sum_indices([1, 2, 3], 10) is None"),
    ("gcd_list", "def gcd_list(nums: list[int]) -> int:\n    '''Return the greatest common divisor of a non-empty list of positive integers.'''",
     "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7, 13]) == 1\nassert gcd_list([42]) == 42\nassert gcd_list([100, 75, 50]) == 25"),
    ("is_prime", "def is_prime(n: int) -> bool:\n    '''Return True if integer n is prime, False otherwise.'''",
     "assert is_prime(-7) is False\nassert is_prime(0) is False\nassert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(97) is True\nassert is_prime(99) is False"),
    ("prime_factors", "def prime_factors(n: int) -> list[int]:\n    '''Return the prime factorization of n >= 2 in non-decreasing order.'''",
     "assert prime_factors(2) == [2]\nassert prime_factors(12) == [2, 2, 3]\nassert prime_factors(84) == [2, 2, 3, 7]\nassert prime_factors(97) == [97]"),
    ("fib", "def fib(n: int) -> int:\n    '''Return the n-th Fibonacci number where fib(0)=0, fib(1)=1 (fast for n up to 50).'''",
     "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(30) == 832040"),
    ("count_vowels", "def count_vowels(s: str) -> int:\n    '''Count ASCII vowels (a,e,i,o,u, case-insensitive) in s.'''",
     "assert count_vowels('Hello World') == 3\nassert count_vowels('AEIOUaeiou') == 10\nassert count_vowels('rhythm') == 0"),
    ("reverse_words", "def reverse_words(s: str) -> str:\n    '''Reverse the order of whitespace-separated words, normalizing multiple spaces to a single space.'''",
     "assert reverse_words('  hello   world  ') == 'world hello'\nassert reverse_words('a b c') == 'c b a'\nassert reverse_words('') == ''"),
    ("is_anagram", "def is_anagram(a: str, b: str) -> bool:\n    '''Return True if a and b are anagrams ignoring spaces and case.'''",
     "assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('Astronomer', 'Moon starer') is True\nassert is_anagram('hello', 'world') is False"),
    ("dedup_preserve_order", "def dedup_preserve_order(items: list) -> list:\n    '''Remove duplicates from items while preserving first-seen order.'''",
     "assert dedup_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]\nassert dedup_preserve_order([]) == []\nassert dedup_preserve_order(['a', 'b', 'a']) == ['a', 'b']"),
    ("rotate_right", "def rotate_right(nums: list[int], k: int) -> list[int]:\n    '''Return a new list rotated right by k positions (handle k >= len(nums) and empty list).'''",
     "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\nassert rotate_right([1, 2, 3], 7) == [3, 1, 2]\nassert rotate_right([], 3) == []"),
    ("chunk_list", "def chunk_list(items: list, size: int) -> list[list]:\n    '''Split items into consecutive chunks of length `size` (last chunk may be shorter).'''",
     "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk_list([], 3) == []\nassert chunk_list([1, 2], 5) == [[1, 2]]"),
    ("transpose", "def transpose(matrix: list[list[int]]) -> list[list[int]]:\n    '''Return the transpose of a rectangular 2D matrix (empty list -> []).'''",
     "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([[1]]) == [[1]]\nassert transpose([]) == []"),
    ("max_subarray_sum", "def max_subarray_sum(nums: list[int]) -> int:\n    '''Return the maximum sum of any non-empty contiguous subarray (Kadane's algorithm).'''",
     "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5,-2,-8]) == -2\nassert max_subarray_sum([1, 2, 3]) == 6"),
    ("longest_common_prefix", "def longest_common_prefix(strs: list[str]) -> str:\n    '''Return the longest common prefix string among strs ('' if empty).'''",
     "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\nassert longest_common_prefix(['dog', 'racecar']) == ''\nassert longest_common_prefix([]) == ''"),
    ("caesar_shift", "def caesar_shift(s: str, k: int) -> str:\n    '''Shift ASCII letters in s forward by k (mod 26), preserving case and leaving non-letters unchanged.'''",
     "assert caesar_shift('Abc-Z!', 2) == 'Cde-B!'\nassert caesar_shift('xyz', 3) == 'abc'\nassert caesar_shift('Hello', -1) == 'Gdkkn'"),
    ("word_freq", "def word_freq(text: str) -> dict[str, int]:\n    '''Return dict mapping lowercase alphabetic words (re.findall(r\"[a-z]+\", text.lower())) to counts.'''",
     "assert word_freq('The cat, and the DOG!') == {'the': 2, 'cat': 1, 'and': 1, 'dog': 1}\nassert word_freq('123 !!!') == {}"),
    ("binary_search", "def binary_search(nums: list[int], target: int) -> int:\n    '''Return index of target in sorted ascending list nums, or -1 if absent.'''",
     "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 2) == -1\nassert binary_search([], 1) == -1"),
    ("is_power_of_two", "def is_power_of_two(n: int) -> bool:\n    '''Return True if integer n is a power of two (1, 2, 4, 8, ...).'''",
     "assert is_power_of_two(1) is True\nassert is_power_of_two(16) is True\nassert is_power_of_two(0) is False\nassert is_power_of_two(-4) is False\nassert is_power_of_two(18) is False"),
    ("digital_root", "def digital_root(n: int) -> int:\n    '''Repeatedly sum decimal digits of non-negative integer n until a single digit remains.'''",
     "assert digital_root(0) == 0\nassert digital_root(38) == 2\nassert digital_root(9999) == 9\nassert digital_root(12345) == 6"),
    ("camel_to_snake", "def camel_to_snake(s: str) -> str:\n    '''Convert CamelCase or camelCase identifier to snake_case (e.g. 'parseHTMLDoc' -> 'parse_html_doc', 'myVarName' -> 'my_var_name').'''",
     "assert camel_to_snake('myVarName') == 'my_var_name'\nassert camel_to_snake('SimpleTest') == 'simple_test'\nassert camel_to_snake('already_snake') == 'already_snake'"),
    ("snake_to_camel", "def snake_to_camel(s: str) -> str:\n    '''Convert snake_case to lowerCamelCase (e.g. 'my_var_name' -> 'myVarName').'''",
     "assert snake_to_camel('my_var_name') == 'myVarName'\nassert snake_to_camel('hello') == 'hello'\nassert snake_to_camel('a_b_c') == 'aBC'"),
    ("count_bits", "def count_bits(n: int) -> int:\n    '''Return the number of 1-bits in the binary representation of non-negative integer n.'''",
     "assert count_bits(0) == 0\nassert count_bits(7) == 3\nassert count_bits(1024) == 1\nassert count_bits(255) == 8"),
    ("missing_number", "def missing_number(nums: list[int]) -> int:\n    '''Given n distinct ints taken from 0..n, return the single missing integer.'''",
     "assert missing_number([3, 0, 1]) == 2\nassert missing_number([0, 1]) == 2\nassert missing_number([1, 2, 3]) == 0"),
    ("move_zeros", "def move_zeros(nums: list[int]) -> list[int]:\n    '''Return a new list with all 0s moved to the end while keeping the relative order of non-zero elements.'''",
     "assert move_zeros([0, 1, 0, 3, 12]) == [1, 3, 12, 0, 0]\nassert move_zeros([0, 0]) == [0, 0]\nassert move_zeros([1, 2]) == [1, 2]"),
    ("product_except_self", "def product_except_self(nums: list[int]) -> list[int]:\n    '''Return list where out[i] is the product of all elements of nums except nums[i] (handle zeros!).'''",
     "assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]\nassert product_except_self([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]\nassert product_except_self([0, 0, 2]) == [0, 0, 0]"),
    ("is_subsequence", "def is_subsequence(s: str, t: str) -> bool:\n    '''Return True if s is a subsequence of t.'''",
     "assert is_subsequence('ace', 'abcde') is True\nassert is_subsequence('aec', 'abcde') is False\nassert is_subsequence('', 'abc') is True"),
    ("majority_element", "def majority_element(nums: list[int]) -> int | None:\n    '''Return the element appearing strictly more than len(nums) // 2 times, or None.'''",
     "assert majority_element([2, 2, 1, 1, 1, 2, 2]) == 2\nassert majority_element([1, 2, 3]) is None\nassert majority_element([1, 1, 2, 2]) is None"),
    ("group_anagrams", "def group_anagrams(words: list[str]) -> list[list[str]]:\n    '''Group anagrams together; sort each group alphabetically and sort groups by their first element.'''",
     "assert group_anagrams(['eat','tea','tan','ate','nat','bat']) == [['ate','eat','tea'], ['bat'], ['nat','tan']]\nassert group_anagrams([]) == []"),
    ("valid_ipv4", "def valid_ipv4(s: str) -> bool:\n    '''Return True if s is a valid dotted-quad IPv4 address (4 octets 0..255, no leading zeros except 0).'''",
     "assert valid_ipv4('192.168.1.1') is True\nassert valid_ipv4('0.0.0.0') is True\nassert valid_ipv4('256.1.1.1') is False\nassert valid_ipv4('01.2.3.4') is False\nassert valid_ipv4('1.2.3') is False"),
    ("eval_rpn", "def eval_rpn(tokens: list[str]) -> int:\n    '''Evaluate Reverse Polish Notation with +, -, *, / (division truncates toward zero).'''",
     "assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['4', '13', '5', '/', '+']) == 6\nassert eval_rpn(['10', '6', '9', '3', '+', '-11', '*', '/', '*', '17', '+', '5', '+']) == 22"),
    ("spiral_order", "def spiral_order(matrix: list[list[int]]) -> list[int]:\n    '''Return all elements of a 2D matrix in clockwise spiral order.'''",
     "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8]]) == [1,2,3,4,8,7,6,5]\nassert spiral_order([]) == []"),
    ("longest_unique_substr", "def longest_unique_substr(s: str) -> int:\n    '''Return the length of the longest substring of s without repeating characters.'''",
     "assert longest_unique_substr('abcabcbb') == 3\nassert longest_unique_substr('bbbbb') == 1\nassert longest_unique_substr('pwwkew') == 3\nassert longest_unique_substr('') == 0"),
]
assert len(_PYTHON_SPECS) == 40


def build_python_tasks() -> list[VerifiableTask]:
    tasks: list[VerifiableTask] = []
    for i, (fn_name, signature, tests) in enumerate(_PYTHON_SPECS):
        prompt = (
            f"Implement the following Python function:\n```python\n{signature}\n```\n"
            f"Put ONLY the complete Python function definition (and any stdlib imports it needs) inside <python>...</python>."
        )
        tasks.append(VerifiableTask(
            id=f"python_{i:02d}",
            family="python",
            prompt=prompt,
            spec={"fn_name": fn_name, "signature": signature, "tests": tests},
        ))
    return tasks


def verify_python(task: VerifiableTask, response: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    code = extract_answer_tag(response, "python")
    if code is None:
        m = re.findall(r"```(?:python|py)?\n(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
        if m:
            code = m[-1].strip()
    if not code:
        return False, "no <python> code found"

    harness = f"{textwrap.dedent(code)}\n\n{task.spec['tests']}\nprint('PASS')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode == 0 and "PASS" in proc.stdout:
        return True, "ok"
    err = (proc.stderr or proc.stdout).strip().splitlines()
    return False, (err[-1] if err else f"exit={proc.returncode}")


# =============================================================================
# Unified Suite API
# =============================================================================

def build_all_tasks(seed: int = 20261226) -> list[VerifiableTask]:
    return (
        build_arith_tasks(seed=seed)
        + build_regex_tasks()
        + build_sql_tasks()
        + build_python_tasks()
    )


def verify_task(task: VerifiableTask, response: str) -> tuple[bool, str]:
    if task.family == "arith":
        return verify_arith(task, response)
    if task.family == "regex":
        return verify_regex(task, response)
    if task.family == "sql":
        return verify_sql(task, response)
    if task.family == "python":
        return verify_python(task, response)
    raise ValueError(f"Unknown family: {task.family}")


def export_json(path: Path) -> None:
    tasks = build_all_tasks()
    payload = {
        "total": len(tasks),
        "families": {fam: sum(1 for t in tasks if t.family == fam) for fam in ("arith", "regex", "sql", "python")},
        "tasks": [asdict(t) for t in tasks],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    # Self-test SQL reference queries & export JSON
    tasks = build_all_tasks()
    for t in tasks:
        if t.family == "sql":
            ok, msg = verify_sql(t, f"<sql>{t.spec['ref_sql']}</sql>")
            assert ok, f"SQL self-test failed on {t.id}: {msg}"
        elif t.family == "arith":
            ok, msg = verify_arith(t, f"<answer>{t.spec['answer']}</answer>")
            assert ok, f"Arith self-test failed on {t.id}: {msg}"
    out = Path(__file__).resolve().parent / "verifiable_tasks.json"
    export_json(out)
    print(f"Verified & exported {len(tasks)} verifiable micro-tasks -> {out}")
