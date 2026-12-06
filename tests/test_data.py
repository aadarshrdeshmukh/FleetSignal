"""Check the fleet simulator's shape, physical bounds, sampling and determinism."""

import pandas as pd
import pytest

from config import METRICS
from data.generate_data import FAULT_TYPES, generate_data


def test_fleet_shape_sampling_and_faults() -> None:
    frame = generate_data(n_servers=12, days=7)
    assert frame.shape == (12 * 7 * 288, 11)
    assert frame.customer_id.nunique() == 2
    assert frame.server_id.nunique() == 12
    assert not frame.isna().any().any()
    assert not frame.duplicated(["server_id", "timestamp"]).any()
    intervals = frame.groupby("server_id").timestamp.diff().dropna()
    assert (intervals == pd.Timedelta(minutes=5)).all()
    assert 0.005 <= frame.is_anomaly.mean() <= 0.03
    assert (frame.is_anomaly == (frame.anomaly_type != "normal")).all()
    assert set(frame.loc[frame.is_anomaly, "anomaly_type"]) == set(FAULT_TYPES)
    assert frame[METRICS].ge(0).all().all()
    assert frame[["cpu_util", "memory_util", "storage_util"]].le(100).all().all()


def test_repeatable_seed() -> None:
    first = generate_data(2, 2)
    pd.testing.assert_frame_equal(first, generate_data(2, 2, seed=42))
    assert not first.equals(generate_data(2, 2, seed=43))


@pytest.mark.parametrize("servers,days", [(0, 2), (2, 0)])
def test_reject_invalid_dimensions(servers: int, days: int) -> None:
    with pytest.raises(ValueError):
        generate_data(servers, days)
