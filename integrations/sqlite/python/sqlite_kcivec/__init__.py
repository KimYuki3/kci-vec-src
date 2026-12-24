"""sqlite-kcivec: vector search inside SQLite (a loadable extension built on KCI-Vec).

The three calls are the ones of the sqlite_vec package, so a program written for it changes two lines:

    import sqlite_kcivec               # was: import sqlite_vec
    db.enable_load_extension(True)
    sqlite_kcivec.load(db)             # was: sqlite_vec.load(db)
    db.execute("create virtual table docs using kcivec(embedding float[384])")   # was: using vec0(...)

Or one line, with the SQL left as it is:  sqlite_kcivec.load(db, vec0=True)
"""
import os, struct, sys

__version__ = "0.1.0a3"
_NAME = {"win32": "kcivec.dll", "darwin": "kcivec.dylib"}.get(sys.platform, "kcivec.so")


def loadable_path():
    """The path of the extension, without its ending, as sqlite3's load_extension takes it."""
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(here, _NAME)):
        raise FileNotFoundError("kcivec: %s is not in %s (this build has no library for this system)" % (_NAME, here))
    return os.path.join(here, "kcivec")


def load(conn, vec0=False):
    """Load the extension into a sqlite3 connection (call conn.enable_load_extension(True) first).

    vec0=True: this connection also takes  USING vec0(...)  as a kcivec table, so SQL written for sqlite-vec runs
    unchanged. Not together with sqlite-vec in one connection; the tables are kcivec tables (sqlite-vec cannot open them).
    """
    if not hasattr(conn, "load_extension"):
        raise RuntimeError("kcivec: this Python's sqlite3 was built without extension loading "
                           "(seen on macOS with the system Python and with the one in /usr/local; the Python of Homebrew can)")
    conn.load_extension(loadable_path())
    if vec0:
        conn.execute("select kcivec_as_vec0()").fetchall()


def serialize_float32(vector):
    """A list of numbers as the float32 blob the tables take."""
    return struct.pack("%sf" % len(vector), *vector)
