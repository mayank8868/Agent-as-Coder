from __future__ import annotations

from abc import ABC, abstractmethod
import pandas as pd


class BaseBankParser(ABC):
    @abstractmethod
    def parse(self, pdf_path: str) -> pd.DataFrame:
        """
        Parse the given PDF path and return a pandas.DataFrame that exactly matches
        the expected CSV for the target bank (column order and values).
        """
        raise NotImplementedError
