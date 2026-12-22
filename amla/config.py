"""Variant parameters derived from the student ID.

a, b, c, d are the last four digits of the student ID, s = abcd,
H = 100 + 10*d is the hidden layer size.

The ID is read from the environment variable AMLA_STUDENT_ID.
DEFAULT_STUDENT_ID is a placeholder (the example from the assignment);
replace it or set the environment variable before producing final results.
"""
import os

DEFAULT_STUDENT_ID = "2917"  # last four digits of the student ID


def variant(student_id=None):
    sid = str(student_id or os.environ.get("AMLA_STUDENT_ID", DEFAULT_STUDENT_ID))
    digits = sid[-4:].zfill(4)
    a, b, c, d = (int(ch) for ch in digits)
    return {"a": a, "b": b, "c": c, "d": d, "s": int(digits), "H": 100 + 10 * d}
