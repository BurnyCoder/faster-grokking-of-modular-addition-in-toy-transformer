"""Boundary cases for independent reconstruction of recorded evidence."""
from scripts.january import window


def test_closed_window_and_budget():
    # A dip exactly at the boundary invalidates the first window.
    history = [(0, .1), (10, .99), (20, 1.), (30, .98), (40, 1.), (60, .99)]
    assert window(history, .99, 40, 20) == (10, 40, 60)
    assert window(history, .99, 39, 20) == (10, None, None)
    assert window(history[:-1], .99, 40, 20) == (10, None, None)
    assert window(history, .99, 9, 20) == (None, None, None)


def test_bracketing_evaluation_isnt_inside_the_window():
    # Once the horizon is covered, a later drop is reported separately.
    assert window([(10, 1.), (20, .99), (50, .4)], .99, 10, 25) == (10, 10, 50)
