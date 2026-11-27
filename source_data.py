"""Read a named table from the manuscript's indexed Source Data workbook."""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


class SourceData:
    def __init__(self, path):
        self.path = Path(path)
        self._sheets = {}
        index = self._read_sheet("Index")
        header = ("Worksheet", "Panel", "Data block", "First row", "Last row", "Data rows")
        start = next((i for i, row in enumerate(index) if row[:6] == header), None)
        if start is None:
            raise ValueError("Expected the table of contents in the Index sheet of Source_Data.xlsx")
        self.tables = [row[:6] for row in index[start + 1:] if row and row[0]]

    def _read_sheet(self, name):
        if name not in self._sheets:
            book = load_workbook(self.path, read_only=True, data_only=True)
            try:
                self._sheets[name] = tuple(book[name].values)
            finally:
                book.close()
        return self._sheets[name]

    def block(self, panel, title_prefix):
        """Return one table identified by its panel and the start of its caption."""
        matches = [row for row in self.tables
                   if row[1] == panel and row[2].startswith(title_prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one table for {panel!r}, {title_prefix!r}. Found {len(matches)}.")
        sheet, _, _, first, last, count = matches[0]
        rows = self._read_sheet(sheet)
        columns = list(rows[first - 2])
        while columns and columns[-1] is None:
            columns.pop()
        if not columns or any(x is None for x in columns) or len(set(columns)) != len(columns):
            raise ValueError(f"Invalid table headings for {panel!r}, {title_prefix!r}")
        data = [row[:len(columns)] for row in rows[first - 1:last]]
        if len(data) != count:
            raise ValueError(f"Unexpected row count for {panel!r}, {title_prefix!r}")
        return pd.DataFrame(data, columns=columns)
