import time
import pyodbc
import pandas as pd
from pmdarima import auto_arima
import matplotlib.pyplot as plt
import numpy as np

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

import warnings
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
WITH Documentos AS (
    SELECT 
        FORMAT(d.FECHA, 'dd/MM/yyyy') AS FECHA,
        pv.nombre + ' ' + pv.apellido AS VENDEDOR,
        CASE WHEN t.NOMBRE = 'Nota de Crédito de Venta' THEN -d.TOTNETO ELSE d.TOTNETO END AS TOTAL_NETO
    FROM DOCU_DB d WITH (NOLOCK)
    LEFT JOIN PERSO_DB pv WITH (NOLOCK) ON d.CODVEND = pv.NUMREG
    LEFT JOIN tidoc_db t WITH (NOLOCK) ON CAST(t.NUM AS VARCHAR(20)) = CAST(d.TIPODOC AS VARCHAR(20))
    WHERE t.NOMBRE IN ('Boleta de Venta', 'Factura de Venta', 'Nota de Crédito de Venta')
)
SELECT FECHA, VENDEDOR, SUM(TOTAL_NETO) AS VENTA_TOTAL
FROM Documentos
GROUP BY FECHA, VENDEDOR
ORDER BY FECHA, VENDEDOR;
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

def fetch_ventas_por_vendedor_dia(limit=None):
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
    df = fetch_ventas_por_vendedor_dia()
    df['FECHA'] = pd.to_datetime(df['FECHA'], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=['FECHA']).groupby(['FECHA','VENDEDOR'], as_index=False)['VENTA_TOTAL'].sum().sort_values(['VENDEDOR','FECHA'])
    print(df.head(10))
    resultados = []
    modelos = {}
    for vendedor, g in df.groupby('VENDEDOR'):
        serie = g.set_index('FECHA')['VENTA_TOTAL'].sort_index().asfreq('D', fill_value=0)
        if len(serie) < 30:
            continue
        test_len = min(30, max(7, len(serie)//10))
        train = serie.iloc[:-test_len]
        test = serie.iloc[-test_len:]
        try:
            modelo = auto_arima(train, seasonal=False, stepwise=True, suppress_warnings=True, error_action="ignore")
            pred = modelo.predict(n_periods=test_len)
            rmse, mae, mape = evaluar_modelo(test.values, pred)
            resultados.append({"VENDEDOR": vendedor, "RMSE": rmse, "MAE": mae, "MAPE_%": mape, "N": int(len(serie)), "TEST_LEN": int(test_len), "ORDER": str(modelo.order)})
            modelos[vendedor] = modelo
        except Exception as e:
            resultados.append({"VENDEDOR": vendedor, "ERROR": str(e)})
    resumen = pd.DataFrame(resultados).sort_values(['MAPE_%','RMSE'], na_position='last')
    print(resumen.head(15))
    ejemplo = next((v for v in df['VENDEDOR'].unique() if v in modelos), None)
    if ejemplo:
        serie_ej = df[df['VENDEDOR']==ejemplo].set_index('FECHA')['VENTA_TOTAL'].sort_index().asfreq('D', fill_value=0)
        test_len = min(30, max(7, len(serie_ej)//10))
        train_ej = serie_ej.iloc[:-test_len]
        test_ej = serie_ej.iloc[-test_len:]
        pred_ej = modelos[ejemplo].predict(n_periods=test_len)
        plt.figure(figsize=(12,6))
        plt.plot(test_ej.index, test_ej.values, label="Real")
        plt.plot(test_ej.index, pred_ej, label="Predicción")
        plt.title(f"Validación: {ejemplo}")
        plt.legend()
        plt.show()
    print(f"Tiempo total: {time.time() - t0:.2f}s")
