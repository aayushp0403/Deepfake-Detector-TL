from src.pipeline.decision import calibrate, decide


def test_calibrate_monotone_and_bounded():
    a, b = 0.36, 0.38
    ps = [calibrate(s, a, b) for s in (0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0)]
    assert all(0 < p < 1 for p in ps) and ps == sorted(ps)


def test_bands():
    assert decide(0.9, 1.0, 0.0).label == "likely_manipulated"
    assert decide(0.1, 1.0, 0.0).label == "likely_authentic"
    assert decide(0.5, 1.0, 0.0).label == "uncertain"
