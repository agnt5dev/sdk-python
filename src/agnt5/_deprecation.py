"""The one way this SDK deprecates something.

Every deprecation warns through :func:`warn_deprecated`, so the warning names
what replaces the deprecated thing and the release that removes it, and each
deprecated public API also says so in its docstring with ``.. deprecated::``.
"""

from __future__ import annotations

import warnings


def warn_deprecated(what: str, *, replacement: str, removed_in: str, stacklevel: int = 3) -> None:
    """Warn that ``what`` is deprecated.

    ``stacklevel`` defaults to the caller of the deprecated function, which is
    the code that has to change.
    """
    warnings.warn(
        f"{what} is deprecated and will be removed in {removed_in}. {replacement}",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
