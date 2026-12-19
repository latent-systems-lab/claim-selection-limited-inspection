"""Transactional local budget reservations; no inference client."""
import sqlite3

GROUPS={'gpt-5.4-nano':'nano_mini','gpt-5.4-mini':'nano_mini','gpt-5.4':'flagship'}
LIMITS={'nano_mini':2250000,'flagship':225000}


class Budget:
    def __init__(self, path):
        self.path=str(path)
        with sqlite3.connect(self.path) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS reservations (request_id TEXT PRIMARY KEY, grp TEXT NOT NULL, bound INTEGER NOT NULL, charged INTEGER, state TEXT NOT NULL)')

    def reserve(self, request_id, model, amount, available):
        if model not in GROUPS or amount <= 0 or available < 0: raise ValueError('invalid budget inputs')
        group=GROUPS[model]
        db=sqlite3.connect(self.path,timeout=30,isolation_level=None)
        try:
            db.execute('BEGIN IMMEDIATE')
            used=db.execute('SELECT COALESCE(SUM(COALESCE(charged,bound)),0) FROM reservations WHERE grp=?',(group,)).fetchone()[0]
            if used+amount > min(LIMITS[group],available):
                db.rollback(); return False
            db.execute('INSERT INTO reservations VALUES (?,?,?,NULL,?)',(request_id,group,amount,'in_flight'))
            db.commit(); return True
        except Exception:
            db.rollback(); raise
        finally: db.close()

    def settle(self, request_id, total_tokens=None):
        """Unknown consumption retains full reservation; never silently refund it."""
        if total_tokens is not None and total_tokens<0: raise ValueError('negative usage')
        with sqlite3.connect(self.path) as db:
            row=db.execute('SELECT bound,state FROM reservations WHERE request_id=?',(request_id,)).fetchone()
            if row is None or row[1] != 'in_flight': raise ValueError('not in flight')
            if total_tokens is not None and total_tokens>row[0]:
                raise ValueError('provider usage exceeded reservation; halt and investigate')
            db.execute('UPDATE reservations SET charged=?,state=? WHERE request_id=?',
                       (total_tokens, 'settled' if total_tokens is not None else 'uncertain',request_id))
