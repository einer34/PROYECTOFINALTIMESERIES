import time
import pyodbc
import pandas as pd
from pmdarima import auto_arima
import numpy as np
import warnings

try:
    from fastapi import HTTPException
except Exception:
    HTTPException = None

class Settings:
    API_NAME = "TIME SERIES ARIMA"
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

warnings.filterwarnings("ignore", message=".*force_all_finite.*")

def pick_driver():
    avail = {d.lower(): d for d in pyodbc.drivers()}
    for name in ["odbc driver 18 for sql server", "odbc driver 17 for sql server", "sql server"]:
        if name in avail:
            return avail[name]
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
    try:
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
                conn = _new_connection(); in_use += 1; return conn
        else:
            if in_use >= settings.MAX_CONNECTIONS:
                msg = "Límite de conexiones alcanzado"
                if HTTPException: raise HTTPException(status_code=503, detail=msg)
                raise RuntimeError(msg)
            conn = _new_connection(); in_use += 1; return conn
    except Exception as e:
        msg = f"Error de conexión a la base de datos: {e}"
        if HTTPException: raise HTTPException(status_code=503, detail=msg)
        raise RuntimeError(msg)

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
        cur = conn.cursor()
        cur.execute(COUNT_QUERY)
        return cur.fetchone()[0]
    finally:
        release_db_connection(conn)

def fetch_ventas_diarias(limit=None):
    conn = None
    try:
        conn = get_db_connection()
        q = DATA_QUERY
        if limit:
            q = q.replace("SELECT FECHA,", f"SELECT TOP ({int(limit)}) FECHA,")
        df = pd.read_sql_query(q, conn)
        return df
    finally:
        release_db_connection(conn)

def evaluar_modelo(y_true, y_pred):
    rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
    mae = float(np.abs(y_true - y_pred).mean())
    mape = float((np.abs((y_true - y_pred) / np.where(y_true==0, np.nan, y_true))).mean() * 100)
    return rmse, mae, mape

if __name__ == "__main__":
    t0 = time.time()
    total = fetch_count()
    print(f"Registros totales (documentos válidos): {total}")

    df = fetch_ventas_diarias()
    df['FECHA'] = pd.to_datetime(df['FECHA'], errors="coerce")
    df = df.dropna(subset=['FECHA']).sort_values('FECHA')
    serie = df.set_index('FECHA')['VENTA_TOTAL'].asfreq('D', fill_value=0)

    if len(serie) < 30:
        raise RuntimeError("Serie insuficiente para modelar.")

    test_len = min(30, max(7, len(serie)//10))
    train = serie.iloc[:-test_len]
    test = serie.iloc[-test_len:]

    t_fit0 = time.perf_counter()
    modelo = auto_arima(train, seasonal=True, m=7, stepwise=True, suppress_warnings=True, error_action="ignore")
    fit_secs = time.perf_counter() - t_fit0

    pred = modelo.predict(n_periods=test_len)
    rmse, mae, mape = evaluar_modelo(test.values, pred)

    ord_p, ord_d, ord_q = modelo.order
    if hasattr(modelo, "seasonal_order"):
        sp, sd, sq, m = modelo.seasonal_order
    else:
        sp, sd, sq, m = (0, 0, 0, 0)
    best_header = f"Best model:  ARIMA({ord_p},{ord_d},{ord_q})({sp},{sd},{sq})[{m}] intercept"
    print(best_header)
    print(f"Total fit time: {fit_secs:.3f} seconds")

    summary_text = str(modelo.summary())
    print(summary_text)

    tabla = pd.DataFrame({"FECHA": test.index, "REAL": test.values, "PRED": pred})
    tabla["ABS_ERR"] = (tabla["REAL"] - tabla["PRED"]).abs()
    tabla["PCT_ERR_%"] = np.where(tabla["REAL"] == 0, np.nan, (tabla["ABS_ERR"]/tabla["REAL"])*100)

    # aplicar formato moneda y 2 decimales
    tabla_fmt = tabla.copy()
    tabla_fmt[["REAL","PRED","ABS_ERR"]] = tabla_fmt[["REAL","PRED","ABS_ERR"]].applymap(lambda x: f"${x:,.2f}")
    tabla_fmt["PCT_ERR_%"] = tabla_fmt["PCT_ERR_%"].apply(lambda x: f"{x:.2f}%" if pd.notnull(x) else "NaN")

    print(tabla_fmt.to_string(index=False))
    tabla.to_excel("ventas_diarias_pred_vs_real.xlsx", index=False) 

    print(f"ORDER={modelo.order} | RMSE={rmse:,.2f} | MAE={mae:,.2f} | MAPE={mape:.2f}% | DAYS={len(serie)} | TEST_LEN={test_len}")

