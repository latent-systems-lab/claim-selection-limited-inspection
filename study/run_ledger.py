import json, sqlite3, time
from contextlib import closing
from functools import wraps
from pathlib import Path

GROUPS = {'gpt-5.4-nano':'nano_mini', 'gpt-5.4-mini':'nano_mini', 'gpt-5.4':'flagship'}
LIMITS = {'nano_mini':2250000, 'flagship':225000}

def begin_immediate(db):
    """Distinguish a failed transaction start from failures after a write."""
    try:
        db.execute('BEGIN IMMEDIATE')
    except sqlite3.OperationalError as exc:
        if str(exc) == 'unable to open database file':
            raise TransactionStartOpenError(str(exc)) from exc
        raise

class TransactionStartOpenError(sqlite3.OperationalError):
    pass

def retry_transaction_start(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        for attempt in range(8):
            try:
                return fn(*args, **kwargs)
            except TransactionStartOpenError:
                if attempt == 7:
                    raise
                time.sleep(min(0.25 * (2 ** attempt), 4))
    return wrapped

class Ledger:
    """Concurrent durable reservations, with no automatic release on process death."""
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self.db()) as d:
            d.executescript('''PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cycles(grp TEXT PRIMARY KEY, cycle TEXT NOT NULL, available INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs(request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, state TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS attempts(request_id TEXT NOT NULL, attempt INTEGER NOT NULL, grp TEXT NOT NULL, cycle TEXT NOT NULL, bound INTEGER NOT NULL, charge INTEGER, state TEXT NOT NULL, usage TEXT, PRIMARY KEY(request_id,attempt));''')
    def db(self):
        d=sqlite3.connect(self.path, timeout=60, isolation_level=None)
        d.execute('PRAGMA busy_timeout=60000')
        return d
    @retry_transaction_start
    def configuration(self, fingerprint):
        with closing(self.db()) as d:
            begin_immediate(d)
            previous=d.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
            if previous and previous[0]!=fingerprint: raise ValueError('configuration drift detected')
            d.execute("INSERT OR IGNORE INTO metadata VALUES ('fingerprint',?)",(fingerprint,))
            d.commit()
    @retry_transaction_start
    def reconcile(self, rid, attempt, total, completed):
        if total < 0: raise ValueError('negative consumption')
        with closing(self.db()) as d:
            begin_immediate(d)
            row=d.execute('SELECT state FROM attempts WHERE request_id=? AND attempt=?',(rid,attempt)).fetchone()
            if not row or row[0] not in ('in_flight','uncertain'): raise ValueError('attempt is not unresolved')
            d.execute("UPDATE attempts SET charge=?,state='settled',usage=? WHERE request_id=? AND attempt=?",(total,json.dumps({'verified_total':total}),rid,attempt))
            d.execute("UPDATE jobs SET state=CASE WHEN state='complete' OR ? THEN 'complete' ELSE 'pending' END WHERE request_id=?",(int(completed),rid))
            d.commit()
    @retry_transaction_start
    def cycle(self, group, name, available, verified=False):
        if group not in LIMITS or available < 0: raise ValueError('invalid cycle allowance')
        with closing(self.db()) as d:
            begin_immediate(d)
            prev=d.execute('SELECT cycle,available FROM cycles WHERE grp=?',(group,)).fetchone()
            if prev is None or prev[0]!=name:
                if not verified: raise ValueError('new allowance cycle requires explicit verification')
                if d.execute("SELECT 1 FROM attempts WHERE grp=? AND state IN ('in_flight','uncertain') LIMIT 1",(group,)).fetchone():
                    raise ValueError('unresolved consumption blocks new cycle; reconcile first')
                d.execute('INSERT OR REPLACE INTO cycles VALUES (?,?,?)',(group,name,min(available,LIMITS[group])))
            elif available != prev[1]:
                # The remaining allowance is measured at cycle start; never increase it in place.
                if available > prev[1]: raise ValueError('cannot increase available quota mid-cycle')
                d.execute('UPDATE cycles SET available=? WHERE grp=?',(available,group))
            d.commit()
    @retry_transaction_start
    def reserve(self, rid, fp, model, bound, max_attempts):
        group=GROUPS[model]
        if bound <= 0: raise ValueError('reservation must be positive')
        with closing(self.db()) as d:
            begin_immediate(d)
            cycle=d.execute('SELECT cycle,available FROM cycles WHERE grp=?',(group,)).fetchone()
            if not cycle: raise ValueError('allowance cycle not verified')
            job=d.execute('SELECT fingerprint,state,attempt FROM jobs WHERE request_id=?',(rid,)).fetchone()
            if job and job[0]!=fp: raise ValueError('configuration drift detected')
            if job and (job[1] in ('complete','in_flight','uncertain','failed') or job[2]>=max_attempts): d.rollback(); return 'skip'
            used=d.execute('SELECT COALESCE(SUM(COALESCE(charge,bound)),0) FROM attempts WHERE grp=? AND cycle=?',(group,cycle[0])).fetchone()[0]
            if used + bound > cycle[1]: d.rollback(); return 'budget'
            attempt=(job[2] if job else 0)+1
            d.execute('INSERT OR REPLACE INTO jobs VALUES (?,?,?,?)',(rid,fp,'in_flight',attempt))
            d.execute('INSERT INTO attempts VALUES (?,?,?,?,?,NULL,?,NULL)',(rid,attempt,group,cycle[0],bound,'in_flight'))
            d.commit(); return attempt
    @retry_transaction_start
    def finish(self, rid, attempt, state, usage):
        # Raw usage counts include cached and reasoning tokens within their parent totals.
        total=None
        if usage is not None:
            a=usage.get('prompt_tokens', usage.get('input_tokens'))
            b=usage.get('completion_tokens', usage.get('output_tokens'))
            if isinstance(a,int) and isinstance(b,int) and a>=0 and b>=0: total=a+b
        with closing(self.db()) as d:
            begin_immediate(d)
            row=d.execute('SELECT bound,state,charge,usage FROM attempts WHERE request_id=? AND attempt=?',(rid,attempt)).fetchone()
            if row and row[1] in ('settled','uncertain') and state=='complete':
                job=d.execute('SELECT state FROM jobs WHERE request_id=?',(rid,)).fetchone()
                if job and job[0]=='complete' and json.loads(row[3]) == usage and row[2] == total:
                    d.rollback(); return row[2],row[0]
            if not row or row[1]!='in_flight': raise ValueError('attempt is not in flight')
            # Overrun is recorded, never hidden. Unknown usage keeps entire reservation.
            ast='settled' if total is not None else 'uncertain'
            d.execute('UPDATE attempts SET charge=?,state=?,usage=? WHERE request_id=? AND attempt=?',(total,ast,json.dumps(usage),rid,attempt))
            jobstate = state if total is not None or state=='pending' else ('complete' if state=='complete' else 'uncertain')
            d.execute('UPDATE jobs SET state=? WHERE request_id=?',(jobstate,rid))
            d.commit()
            return total, row[0]
    def status(self):
        with closing(self.db()) as d:
            return {'cycles':d.execute('SELECT grp,cycle,available FROM cycles').fetchall(), 'jobs':d.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state').fetchall(), 'attempts':d.execute('SELECT grp,cycle,state,COUNT(*),SUM(COALESCE(charge,bound)) FROM attempts GROUP BY grp,cycle,state').fetchall()}
