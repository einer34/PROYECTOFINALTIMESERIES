import os
import time
import numpy as np
import pandas as pd
import pyodbc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
np.random.seed(42)
warnings.filterwarnings("ignore", message=".*force_all_finite.*")

class Settings:
    API_NAME = "TIME SERIES LSTM"
    API_VERSION = "1.0"
    DB_CONNECTION_TIMEOUT = 120
    DB_QUERY_TIMEOUT = 120
    HOST = "0.0.0.0"
    PORT = 8081
    RELOAD = True
    MAX_CONNECTIONS = 20

settings = Settings()

server_host = '172.19.128.1'
server_port = 1433
database = 'MTRANSFER04B'
username = 'sa'
password = 'Admin123'

def pick_driver():
    avail = {d.lower(): d for d in pyodbc.drivers()}
    for name in ["odbc driver 18 for sql server", "odbc driver 17 for sql server", "sql server"]:
        if name in avail: return avail[name]
    raise RuntimeError("No hay driver ODBC de SQL Server instalado.")

DRIVER = pick_driver()

connection_string = (
    f"DRIVER={{{DRIVER}}};"
    f"SERVER={server_host},{server_port};"
    f"DATABASE={database};UID={username};PWD={password};"
    "Encrypt=no;TrustServerCertificate=yes;"
    f"Connect Timeout={settings.DB_CONNECTION_TIMEOUT};"
    "MARS_Connection=yes;"
)

active_connections = []
in_use = 0

def _new_connection():
    conn = pyodbc.connect(connection_string, autocommit=False)
    conn.timeout = settings.DB_QUERY_TIMEOUT
    return conn

def get_db_connection():
    global in_use
    if active_connections:
        conn = active_connections.pop()
        try:
            conn.timeout = settings.DB_QUERY_TIMEOUT
            conn.cursor().execute("SELECT 1").fetchone()
            in_use += 1
            return conn
        except Exception:
            try: conn.close()
            except Exception: pass
    if in_use >= settings.MAX_CONNECTIONS:
        raise RuntimeError("Límite de conexiones alcanzado")
    conn = _new_connection(); in_use += 1; return conn

def release_db_connection(conn):
    global in_use
    if conn is None: return
    try:
        conn.timeout = 3
        conn.cursor().execute("SELECT 1").fetchone()
        if len(active_connections) < settings.MAX_CONNECTIONS: active_connections.append(conn)
        else: conn.close()
    except Exception:
        try: conn.close()
        except Exception: pass
    finally:
        in_use = max(0, in_use - 1)

COUNT_QUERY = """
SELECT COUNT(*)
FROM DOCU_DB d
LEFT JOIN tidoc_db t ON CAST(t.NUM AS VARCHAR(20)) = CAST(d.TIPODOC AS VARCHAR(20))
WHERE t.NOMBRE IN ('Boleta de Venta', 'Factura de Venta', 'Nota de Crédito de Venta', 'Nota Débito Venta');
"""

DATA_QUERY = """
WITH Base AS (
    SELECT 
        CAST(d.FECHA AS date) AS FECHA,
        CASE WHEN t.NOMBRE = 'Nota de Crédito de Venta' THEN -d.TOTNETO ELSE d.TOTNETO END AS TOTAL_NETO
    FROM DOCU_DB d WITH (NOLOCK)
    LEFT JOIN tidoc_db t WITH (NOLOCK)
        ON CAST(t.NUM AS VARCHAR(20)) = CAST(d.TIPODOC AS VARCHAR(20))
    WHERE t.NOMBRE IN ('Boleta de Venta', 'Factura de Venta', 'Nota de Crédito de Venta')
)
SELECT FECHA, SUM(TOTAL_NETO) AS VENTA_TOTAL
FROM Base
GROUP BY FECHA
ORDER BY FECHA;
"""

def fetch_count():
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor(); cur.execute(COUNT_QUERY)
        return cur.fetchone()[0]
    finally:
        release_db_connection(conn)

def fetch_ventas_diarias(limit=None):
    conn = None
    try:
        conn = get_db_connection()
        q = DATA_QUERY
        if limit: q = q.replace("SELECT FECHA,", f"SELECT TOP ({int(limit)}) FECHA,")
        df = pd.read_sql_query(q, conn)
        return df
    finally:
        release_db_connection(conn)

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return float(np.nanmean(np.where(denom == 0, np.nan, np.abs(y_true - y_pred) / denom)) * 100)

def evaluar(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
    mae = float(np.abs(y_true - y_pred).mean())
    mape = float((np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))).mean() * 100)
    s = smape(y_true, y_pred)
    return rmse, mae, mape, s

def make_sliding_windows(arr, lookback):
    X, y = [], []
    for i in range(lookback, len(arr)):
        X.append(arr[i - lookback:i])
        y.append(arr[i])
    X = np.array(X).reshape(-1, lookback, 1)
    y = np.array(y).reshape(-1, 1)
    return X, y

if __name__ == "__main__":
    t0 = time.time()
    total = fetch_count()
    print(f"Registros totales (documentos válidos): {total}")

    df = fetch_ventas_diarias()
    df['FECHA'] = pd.to_datetime(df['FECHA'], errors="coerce")
    df = df.dropna(subset=['FECHA']).sort_values('FECHA')
    serie = df.set_index('FECHA')['VENTA_TOTAL'].asfreq('D', fill_value=0).astype(float)

    if len(serie) < 120:
        raise RuntimeError("Se requieren al menos 120 días para LSTM.")

    test_len = min(30, max(7, len(serie)//10))

    scaler = MinMaxScaler()
    y_all = serie.values.reshape(-1, 1)
    y_scaled = scaler.fit_transform(y_all).flatten()
    lookback = 28
    X_all, y_all_target = make_sliding_windows(y_scaled, lookback)

    split = len(serie) - test_len - lookback
    if split <= 0:
        raise RuntimeError("Split inválido; ajusta test_len o lookback.")

    X_train, y_train = X_all[:split], y_all_target[:split]
    X_test, y_test = X_all[split:], y_all_target[split:]

    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=(lookback, 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")

    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    rl = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=0)

    t_fit = time.perf_counter()
    model.fit(X_train, y_train, validation_split=0.1, epochs=200, batch_size=32, callbacks=[es, rl], verbose=0)
    fit_secs = time.perf_counter() - t_fit

    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
    y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    rmse, mae, mape, s = evaluar(y_test_inv, y_pred)

    idx_test = serie.index[-test_len:]
    tabla = pd.DataFrame({"FECHA": idx_test, "REAL": y_test_inv, "PRED_LSTM": y_pred})
    tabla["ABS_ERR"] = (tabla["REAL"] - tabla["PRED_LSTM"]).abs()
    tabla["PCT_ERR_%"] = np.where(tabla["REAL"] == 0, np.nan, (tabla["ABS_ERR"]/tabla["REAL"])*100)

    fmt_money = lambda x: f"${x:,.2f}"
    tabla_fmt = tabla.copy()
    for col in ["REAL","PRED_LSTM","ABS_ERR"]:
        tabla_fmt[col] = tabla_fmt[col].apply(fmt_money)
    tabla_fmt["PCT_ERR_%"] = tabla_fmt["PCT_ERR_%"].apply(lambda x: f"{x:.2f}%" if pd.notnull(x) else "NaN")

    print("\n=== RESUMEN LSTM ===")
    print("Arquitectura: LSTM(64)->Dropout(0.2)->LSTM(32)->Dropout(0.2)->Dense(1)")
    print(f"Total fit time: {fit_secs:.3f} seconds")
    print(f"RMSE={rmse:,.2f} | MAE={mae:,.2f} | MAPE={mape:.2f}% | SMAPE={s:.2f}% | N={len(serie)} | TEST_LEN={test_len}")

    print("\n=== TABLA REAL vs PRED (LSTM) ===")
    print(tabla_fmt.to_string(index=False))

    tabla.to_excel("ventas_diarias_pred_vs_reallstm.xlsx", index=False) 

    print(f"\nTiempo total: {time.time() - t0:.2f}s")
