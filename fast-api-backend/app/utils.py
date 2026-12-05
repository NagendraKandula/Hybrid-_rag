import re


def parse_year(text: str | None) -> int | None:
    """'FY2024' -> 2024, 'FY24' -> 2024, 'March 31, 2023' -> 2023, '2023-24' -> 2024"""
    if not text:
        return None
    s = str(text)
    m = re.search(r"20\d{2}\s*[-/–]\s*(\d{2})\b", s)          # 2023-24 -> 2024
    if m:
        return 2000 + int(m.group(1))
    m = re.findall(r"(20\d{2})", s)
    if m:
        return int(m[-1])
    m = re.search(r"FY\s?'?(\d{2})\b", s, re.I)
    if m:
        return 2000 + int(m.group(1))
    return None
