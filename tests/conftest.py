import pytest

from analyst import config


@pytest.fixture
def datasets_dir(tmp_path, monkeypatch):
    """Point uploads at a throw-away folder so tests never touch real data/datasets."""
    d = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", d)
    return d


SHOP_CSV = (
    "Order ID,Product,Amount,Order Date\n"
    "1,Pen,10.5,2024-01-05\n2,Book,99,2024-02-11\n3,Pen,12,2024-03-01\n"
).encode()
