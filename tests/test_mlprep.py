import numpy as np

from versa.utils.mlprep import generate_overlapping_windows


def test_consecutive_sclk_full_windows():
    data = np.array([10., 11., 12., 13., 14.])
    labels = np.array([0, 0, 1, 0, 1])
    sclk = np.array([100, 101, 102, 103, 104])
    win_len = 3

    windows, lbls, sclks = generate_overlapping_windows(data, labels, sclk, win_len)

    # Expect windows anchored at ticks 102, 103, 104
    assert windows.shape == (3, 3)
    np.testing.assert_array_equal(sclks, np.array([102, 103, 104]))
    np.testing.assert_array_equal(lbls, np.array([1, 0, 1]))
    np.testing.assert_array_equal(windows[0], np.array([10., 11., 12.]))
    np.testing.assert_array_equal(windows[1], np.array([11., 12., 13.]))
    np.testing.assert_array_equal(windows[2], np.array([12., 13., 14.]))


def test_gappy_sclk_with_min_valid_points_and_nans():
    data = np.array([1., 2., 3., 4.])
    labels = np.array([0, 0, 1, 0])
    # Gap at 102 (missing), present 103
    sclk = np.array([100, 101, 103, 104])
    win_len = 3

    # Require all ticks present (default = window_length). Only anchors 103 and 104 considered.
    windows, lbls, sclks = generate_overlapping_windows(data, labels, sclk, win_len)
    # For tick 103 window [101, 102, 103] -> 102 missing => only 2 valid, drop
    # For tick 104 window [102, 103, 104] -> 102 missing => only 2 valid, drop
    assert windows.size == 0

    # Now allow 2 valid ticks
    windows2, lbls2, sclks2 = generate_overlapping_windows(data, labels, sclk, win_len, min_valid_data_points=2)
    # Anchors at 101, 103 and 104 should now be kept; 101 has [99,100,101]
    assert windows2.shape == (3, 3)
    np.testing.assert_array_equal(sclks2, np.array([101, 103, 104]))
    np.testing.assert_array_equal(lbls2, np.array([0, 1, 0]))
    # For 101: [99, 100, 101] -> [NaN, 1., 2.]
    np.testing.assert_allclose(windows2[0], np.array([np.nan, 1., 2.]), equal_nan=True)
    # For 103: [101, 102, 103] -> [2., NaN, 3.]
    np.testing.assert_allclose(windows2[1], np.array([2., np.nan, 3.]), equal_nan=True)
    # For 104: [102, 103, 104] -> [NaN, 3., 4.]
    np.testing.assert_allclose(windows2[2], np.array([np.nan, 3., 4.]), equal_nan=True)


def test_duplicate_sclk_uses_most_recent_sample():
    data = np.array([5., 6., 7., 8.])
    labels = np.array([0, 0, 0, 1])
    # Duplicate tick 101 appears twice; most recent value should be used
    sclk = np.array([100, 101, 101, 102])
    win_len = 3

    windows, lbls, sclks = generate_overlapping_windows(data, labels, sclk, win_len, min_valid_data_points=2)

    # Anchors at ticks 100, 101, 101, 102 but only windows with >=2 valid kept
    # Kept windows should be for 101 (first), 101 (second), and 102
    assert windows.shape[1] == 3
    np.testing.assert_array_equal(sclks, np.array([101, 101, 102]))
    # For 101 (first occurrence): [99, 100, 101] -> [NaN, 5., 6.]
    np.testing.assert_allclose(windows[0], np.array([np.nan, 5., 6.]), equal_nan=True)
    # For 101 (second occurrence): [99, 100, 101] -> [NaN, 5., 7.]
    np.testing.assert_allclose(windows[1], np.array([np.nan, 5., 7.]), equal_nan=True)
    # For 102: [100, 101, 102] -> [5., 7., 8.]
    np.testing.assert_allclose(windows[2], np.array([5., 7., 8.]), equal_nan=True)

