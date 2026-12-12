"""One background job at a time (scan / re-match / sync) with live progress."""
import threading
import time
import traceback

import engine

_lock = threading.Lock()
_cancel = threading.Event()
STATE = dict(running=False, kind=None, phase="idle", message="", total=0, done=0,
             started=None, finished=None, error=None, summary="", cancelled=False)


def snapshot():
    with _lock:
        return dict(STATE)


def update(**kw):
    with _lock:
        STATE.update(kw)


def start(kind):
    with _lock:
        if STATE["running"]:
            return False
        STATE.update(running=True, kind=kind, phase="Starting", message="", total=0, done=0,
                     started=time.time(), finished=None, error=None, summary="", cancelled=False)
    _cancel.clear()
    threading.Thread(target=_run, args=(kind,), daemon=True).start()
    return True


def cancel():
    _cancel.set()


def _run(kind):
    ctl = engine.Control(progress=update, cancel=_cancel)
    try:
        if kind == "scan":
            summary = engine.run_scan(ctl, force=False)
        elif kind == "force":
            summary = engine.run_scan(ctl, force=True)
        elif kind == "rematch":
            summary = engine.run_rematch(ctl)
        elif kind == "sync":
            summary = engine.run_sync(ctl)
        else:
            raise ValueError(kind)
        update(summary=summary)
    except Exception as e:  # shown in the UI
        traceback.print_exc()
        update(error="%s: %s" % (type(e).__name__, e))
    finally:
        update(running=False, phase="Finished", finished=time.time(), cancelled=_cancel.is_set())
