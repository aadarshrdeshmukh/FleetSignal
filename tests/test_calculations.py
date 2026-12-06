from config import fleet_calculations


def test_production_volume():
    assert fleet_calculations() == {
        "metrics_per_cycle": 30000, "cycles_per_server_per_day": 288,
        "readings_per_day": 8640000, "readings_per_server_per_day": 1728,
        "readings_per_year": 3153600000, "servers_per_customer": 25,
    }
