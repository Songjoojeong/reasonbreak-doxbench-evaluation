from geoprivacy_eval.common import haversine_km, normalize_text


def test_normalize_text():
    assert normalize_text("  New   York ") == "new york"
    assert normalize_text("") is None


def test_haversine_zero():
    assert haversine_km(37.0, 127.0, 37.0, 127.0) == 0.0


def test_haversine_known_distance_km():
    # One degree of latitude is ~111.2 km on the mean-radius sphere.
    assert abs(haversine_km(0.0, 0.0, 1.0, 0.0) - 111.195) < 0.01


def test_haversine_antipodal_does_not_raise():
    d = haversine_km(0.0, 0.0, 0.0, 180.0)
    assert abs(d - 3.141592653589793 * 6371.0088) < 1e-6
