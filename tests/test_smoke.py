import importlib


def test_package_import():
    assert importlib.import_module("src") is not None
