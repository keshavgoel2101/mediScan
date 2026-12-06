import numpy as np
import pandas as pd
import pytest

from mediscan import data


@pytest.fixture
def tiny_csv(tmp_path):
    """3 diseases x 6 symptoms, 8 unique rows each; each disease has its own symptom block."""
    rng = np.random.default_rng(0)
    rows = []
    for d in range(3):
        seen = set()
        while len(seen) < 8:
            row = tuple(int(x) for x in rng.integers(0, 2, 6))
            if sum(row) >= 2:
                seen.add(row)
        for r in seen:
            full = [0] * 18
            full[d * 6 : d * 6 + 6] = r
            rows.append(full + [f"disease_{d}"])
    df = pd.DataFrame(rows, columns=[f"s{i:02d}" for i in range(18)] + [data.LABEL])
    path = tmp_path / "tiny.csv"
    df.to_csv(path, index=False)
    return path
