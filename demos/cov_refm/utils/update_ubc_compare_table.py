"""Update the last four columns of a LaTeX table, matching rows on the first column.

Usage:  python update_table.py table_a.tex table_b.tex > table_a_updated.tex
Or:     from update_table import update_table
"""
import re
import sys

N_VALUES = 4  # T_n, V_d/W, theta_y, theta_u


def split_row(line):
    """Split a line into (cells, tail), where tail is the closing \\\\ and anything after."""
    body, sep, rest = line.partition(r"\\")
    return body.split("&"), sep + rest


def normalise(key):
    """Make 'WLF\\_1941\\_2' and 'WLF_1941_2' compare equal."""
    return key.replace("\\_", "_").strip()


def parse_updates(table_b):
    updates = {}
    for line in table_b.splitlines():
        cells, _ = split_row(line)
        if len(cells) != N_VALUES + 1:
            continue  # blank lines, rules, headers
        key = normalise(cells[0])
        if key in updates:
            raise ValueError(f"Duplicate archetype in Table B: {key}")
        updates[key] = [c.strip() for c in cells[1:]]
    return updates


def update_table(table_a, table_b):
    """Return (new_table, updated_keys, unused_keys). Other text is left untouched."""
    updates = parse_updates(table_b)
    updated, output = [], []
    for line in table_a.splitlines():
        cells, tail = split_row(line)
        key = normalise(cells[0])
        if len(cells) > N_VALUES and key in updates:
            cells[-N_VALUES:] = [f" {v} " for v in updates[key]]
            line = "&".join(cells).rstrip() + (f" {tail}" if tail else "")
            updated.append(key)
        output.append(line)
    unused = [k for k in updates if k not in updated]
    return "\n".join(output), updated, unused


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as a, open(sys.argv[2], encoding="utf-8") as b:
        new_table, updated, unused = update_table(a.read(), b.read())
    print(new_table)
    # Report to stderr so it stays out of the redirected table
    print(f"Updated {len(updated)} rows.", file=sys.stderr)
    if unused:
        print(f"In Table B but not Table A ({len(unused)}): {', '.join(unused)}", file=sys.stderr)


if __name__ == "__main__":
    main()
