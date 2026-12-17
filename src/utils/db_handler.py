import pandas as pd
import sqlite3


def add_test_logs_table(db_path='confusion_results.db'):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS test_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT,
            log_file TEXT,
            dataset TEXT,
            augmentation_info TEXT,
            transform TEXT,
            batch_size INTEGER,
            lr REAL,
            test_loss REAL,
            accuracy REAL,
            correct INTEGER,
            total INTEGER
        )
    ''')

    conn.commit()
    conn.close()
    print("✅ Table `test_logs` added or already existed.")


def add_training_logs_table(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT,
            log_file TEXT,
            dataset TEXT,
            augmentation_info TEXT,
            transform TEXT,
            batch_size INTEGER,
            lr REAL,
            epoch INTEGER,
            train_loss REAL,
            val_loss REAL,
            accuracy REAL,
            elapsed_time REAL
        )
    ''')
    conn.commit()
    conn.close()
    print("✅ Table `training_logs` added or already existed.")


def add_training_runs_table(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT,
            log_file TEXT UNIQUE,
            dataset TEXT,
            augmentation_info TEXT,
            transform TEXT,
            batch_size INTEGER,
            lr REAL,
            total_train_time REAL
        )
    ''')
    conn.commit()
    conn.close()
    print("✅ Table `training_runs` added or already existed.")


def init_database(db_path='confusion_results.db'):
    add_test_logs_table(db_path)
    add_training_logs_table(db_path)
    add_training_runs_table(db_path)


def insert_training_logs(data, db_path='confusion_results.db', overwrite=False):
    if not data:
        print("⚠️ No training data to insert.")
        return

    log_file = data[0]['log_file']
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('SELECT COUNT(*) FROM training_logs WHERE log_file = ?', (log_file,))
    existing_count = cursor.fetchone()[0]

    if existing_count > 0:
        if overwrite:
            print(f"Overwriting existing training logs: {log_file} ({existing_count} rows)")
            cursor.execute('DELETE FROM training_logs WHERE log_file = ?', (log_file,))
        else:
            print(f"⏩ Skipped training logs: '{log_file}' already in database")
            conn.close()
            return

    for row in data:
        cursor.execute('''
            INSERT INTO training_logs (
                model_id, log_file, dataset, augmentation_info,
                transform, batch_size, lr, epoch,
                train_loss, val_loss, accuracy, elapsed_time
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            row['model_id'], row['log_file'], row['dataset'], row['augmentation_info'],
            row['transform'], row['batch_size'], row['lr'], row['epoch'],
            row['train_loss'], row['val_loss'], row['accuracy'], row['elapsed_time']
        ))

    conn.commit()
    conn.close()
    print(f"✅ Inserted {len(data)} row(s) to training_logs for: {log_file}")


def insert_test_logs(data, db_path='confusion_results.db', overwrite=False):
    if not data:
        print("⚠️ No test data to insert.")
        return

    log_file = data[0]['log_file']
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('SELECT COUNT(*) FROM test_logs WHERE log_file = ?', (log_file,))
    exists = cursor.fetchone()[0]

    if exists > 0:
        if overwrite:
            print(f"Overwriting test log: {log_file}")
            cursor.execute('DELETE FROM test_logs WHERE log_file = ?', (log_file,))
        else:
            print(f"⏩ Skipped test log: {log_file}")
            conn.close()
            return

    for row in data:
        cursor.execute('''
            INSERT INTO test_logs (
                model_id, log_file, dataset, augmentation_info, transform,
                batch_size, lr, test_loss, accuracy, correct, total
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            row['model_id'], row['log_file'], row['dataset'], row['augmentation_info'], row['transform'],
            row['batch_size'], row['lr'], row['test_loss'], row['accuracy'], row['correct'], row['total']
        ))

    conn.commit()
    conn.close()
    print(f"✅ Inserted test log for: {log_file}")


def insert_training_run(data, db_path='confusion_results.db', overwrite=False):
    if not data:
        print("⚠️ No training run data to insert.")
        return

    first = data[0]
    log_file = first['log_file']
    total_time = first.get('total_train_time')

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('SELECT COUNT(*) FROM training_runs WHERE log_file = ?', (log_file,))
    exists = cursor.fetchone()[0]

    if exists > 0:
        if overwrite:
            print(f"Overwriting training run: {log_file}")
            cursor.execute('DELETE FROM training_runs WHERE log_file = ?', (log_file,))
        else:
            print(f"⏩ Skipped training run: {log_file}")
            conn.close()
            return

    cursor.execute('''
        INSERT INTO training_runs (
            model_id, log_file, dataset, augmentation_info,
            transform, batch_size, lr, total_train_time
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        first['model_id'], first['log_file'], first['dataset'], first['augmentation_info'],
        first['transform'], first['batch_size'], first['lr'], total_time
    ))

    conn.commit()
    conn.close()
    print(f"✅ Inserted training run for: {log_file}")


def _quote_table_name(table_name: str) -> str:
    """Quote one SQLite identifier, never a SQL expression or qualified path."""
    if not isinstance(table_name, str) or not table_name or "\x00" in table_name:
        raise ValueError("Invalid table name")
    return '"' + table_name.replace('"', '""') + '"'


def drop_table(table_name, db_path='confusion_results.db'):
    from contextlib import closing
    identifier = _quote_table_name(table_name)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(f'DROP TABLE IF EXISTS {identifier}')
    print(f"🗑️ Dropped table `{table_name}` (if it existed).")


def show_table(table_name='training_logs', db_path='confusion_results.db'):
    conn = None
    try:
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', 0)
        pd.set_option('display.max_colwidth', None)

        conn = sqlite3.connect(db_path)
        df = pd.read_sql(f"SELECT * FROM {_quote_table_name(table_name)}", conn)  # nosec B608: quoted identifier

        print(f"\n📋 Showing table: {table_name}")
        print(df)

    except Exception as e:
        print(f"❌ Error reading table `{table_name}`: {e}")
    finally:
        if conn is not None:
            conn.close()


# V5.2 is a separate database. A snapshot owns every derived record.
SCHEMA_VERSION = 54
_SCHEMA = (
    """CREATE TABLE snapshots(
        snapshot TEXT PRIMARY KEY, dataset TEXT, panel TEXT, metric TEXT,
        UNIQUE(dataset,panel,metric))""",
    """CREATE TABLE snapshot_integrity(
        snapshot TEXT PRIMARY KEY REFERENCES snapshots ON DELETE CASCADE,
        sha256 TEXT NOT NULL)""",
    """CREATE TABLE sources(
        snapshot TEXT REFERENCES snapshots ON DELETE CASCADE,
        kind TEXT, path TEXT, sha256 TEXT, PRIMARY KEY(snapshot,path))""",
    """CREATE TABLE runs(
        snapshot TEXT REFERENCES snapshots ON DELETE CASCADE,
        model TEXT, log_sha256 TEXT, config TEXT, hardware TEXT,
        run_id TEXT, checkpoint_id TEXT, checkpoint_path TEXT,
        seconds REAL CHECK(seconds>0), error TEXT, PRIMARY KEY(snapshot,model))""",
    """CREATE TABLE epochs(
        snapshot TEXT, model TEXT, position INTEGER, epoch INTEGER,
        seconds REAL, train_loss REAL, val_loss REAL, accuracy_pct REAL,
        PRIMARY KEY(snapshot,model,position),
        FOREIGN KEY(snapshot,model) REFERENCES runs ON DELETE CASCADE)""",
    """CREATE TABLE quality(
        snapshot TEXT REFERENCES snapshots ON DELETE CASCADE,
        model TEXT, scenario TEXT, accuracy REAL CHECK(accuracy BETWEEN 0 AND 1),
        checkpoint_path TEXT, PRIMARY KEY(snapshot,model,scenario))""",
)


def snapshot_digest(db, snapshot):
    """Canonical digest of stored rows (not a signature against malicious edits)."""
    import hashlib
    import json
    h = hashlib.sha256()
    # Reuse the encoder, keeping the exact canonical JSON and row ordering.
    encode = json.JSONEncoder(ensure_ascii=False, allow_nan=False,
                              separators=(',', ':')).encode
    for table in ('snapshots', 'sources', 'runs', 'epochs', 'quality'):
        h.update(table.encode() + b'\0')
        rows = db.execute(f'SELECT * FROM {table} WHERE snapshot=?', (snapshot,))  # nosec B608: literal table allowlist
        for row in sorted(encode(tuple(r)) for r in rows):
            h.update(row.encode('utf8') + b'\n')
    return h.hexdigest()


def verify_snapshot(db, snapshot):
    expected = db.execute('SELECT sha256 FROM snapshot_integrity WHERE snapshot=?',
                          (snapshot,)).fetchone()
    if not expected or snapshot_digest(db, snapshot) != expected[0]:
        raise ValueError('Derived snapshot integrity failure; rebuild in a fresh database')


def store_snapshot(path, scope, snapshot, tables, replace=False):
    """Replace one validated scope. Never migrate an existing legacy database."""
    from contextlib import closing
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
            for sql in _SCHEMA:
                db.execute(sql)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise ValueError("Use a new V5.4 database")
        old = db.execute("SELECT snapshot FROM snapshots WHERE dataset=? AND panel=? AND metric=?",
                         scope).fetchone()
        if old:
            if old[0] == snapshot:
                verify_snapshot(db, snapshot)
                return snapshot
            if not replace:
                raise ValueError("Changed snapshot requires explicit replacement")
            db.execute("DELETE FROM snapshots WHERE snapshot=?", old)
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", (snapshot, *scope))
        for name in ("sources", "runs", "epochs", "quality"):
            records = tables[name]
            if records:
                placeholders = ",".join("?" for _ in range(len(records[0])+1))
                db.executemany(f"INSERT INTO {name} VALUES ({placeholders})",  # nosec B608: literal names, bound values
                               ((snapshot, *row) for row in records))
        db.execute('INSERT INTO snapshot_integrity VALUES (?,?)',
                   (snapshot, snapshot_digest(db, snapshot)))
    return snapshot
