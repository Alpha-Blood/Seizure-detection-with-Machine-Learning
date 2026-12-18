"""Basic package import smoke test."""


def test_package_imports() -> None:
    """The installed source package can be imported."""
    import eegseizure

    assert eegseizure.__version__
