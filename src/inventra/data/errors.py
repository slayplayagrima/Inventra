"""Errors raised when input data does not meet the expected contract."""


class DataValidationError(ValueError):
    """Input data broke a schema or structural rule.

    The message always names the file, the column (when one is involved) and the problem, so a
    failed run points straight at what to fix.
    """

    def __init__(self, file: str, column: str | None, problem: str) -> None:
        self.file = file
        self.column = column
        self.problem = problem
        where = f"column {column!r}" if column is not None else "file"
        super().__init__(f"{file}: {where}: {problem}")
