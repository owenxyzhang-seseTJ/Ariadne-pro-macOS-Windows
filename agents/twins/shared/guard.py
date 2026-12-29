"""A non-blocking cross-platform advisory lock released on process exit."""

from contextlib import contextmanager
import os


@contextmanager
def exclusive(path):
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)

            def lock():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        try:
            lock()
        except OSError as error:
            raise ValueError("Another client already owns this case.") from error
        yield
