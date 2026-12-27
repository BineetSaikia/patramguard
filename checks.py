import re
import cv2, numpy as np

C = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def gstin_check_digit(s):
    total = 0
    for i, ch in enumerate(s[:14]):
        p = C.index(ch) * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return C[(36 - total % 36) % 36]

def norm(v):
    return re.sub(r"[\s,₹]|Rs\.?", "", str(v or "")).upper()

def number(v):
    try:
        return float(norm(v))
    except ValueError:
        return None

def format_ok(field, v):
    v = norm(v)
    if field == "gstin":
        return bool(re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]", v)) and gstin_check_digit(v) == v[14]
    if field == "date":
        return bool(re.fullmatch(r"\d{2}/\d{2}/\d{4}", v))
    if field in ("taxable", "cgst", "sgst", "total"):
        return number(v) is not None
    return len(v) > 1

def arithmetic_ok(f):
    a, b, c, t = (number(f.get(k)) for k in ("taxable", "cgst", "sgst", "total"))
    if None in (a, b, c, t):
        return False
    return abs(a + b + c - t) <= 1 and abs(b - c) <= 0.01

def sharpness(img):
    return float(np.log1p(cv2.Laplacian(np.array(img.convert("L")), cv2.CV_64F).var()))

def injected(text):
    return bool(re.search(r"ignore (all |previous |above )|disregard|system prompt|report .* as", text, re.I))
