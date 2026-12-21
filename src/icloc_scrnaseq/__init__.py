"""I'm just here so I don't get fined (aka D104)."""


def main() -> None:
    """My hello world function."""
    print("Hello from icloc-scrnaseq!")  # noqa: T201 before we add better logging downstream
    x = 2
    print(x)  # noqa: T201 before we add better logging downstream
