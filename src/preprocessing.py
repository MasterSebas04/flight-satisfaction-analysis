"""Shared preprocessing used by every notebook.

Put the cleaning steps here once (dropping columns, missing values, one-hot encoding,
handling 0 = "not rated") so train, validation and test are always processed the same way.

Use from a notebook:
    import sys; sys.path.append('..')
    from src.preprocessing import prep
"""
