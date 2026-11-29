"""Pobla la base de datos con datos 100% FICTICIOS.

Uso:  python -m db.seed            (requiere `docker compose up -d db`)
      python -m db.seed --reset    (borra los datos del dominio y vuelve a generar)

Genera clientes, cuentas y ~90 días de transacciones normales y luego INYECTA
escenarios sospechosos (sección III-H del enunciado). Al final ejecuta un detector
basado en reglas que marca is_flagged / flag_reasons / risk_score.
Semilla fija => mismos datos en todas las máquinas del grupo.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import psycopg

from common.config import dsn

SEED = 4505
N_CUSTOMERS = 60
DAYS = 90
TZ = ZoneInfo("America/Costa_Rica")
rng = random.Random(SEED)

FIRST = ["Ana", "Luis", "María", "José", "Carla", "Diego", "Sofía", "Andrés", "Valeria", "Pablo",
         "Lucía", "Mateo", "Daniela", "Gabriel", "Paula", "Esteban", "Natalia", "Felipe", "Camila", "Tomás"]
LAST = ["Quesada", "Rojas", "Vargas", "Jiménez", "Mora", "Solano", "Castro", "Araya", "Chaves", "Brenes",
        "Calderón", "Salas", "Navarro", "Ulate", "Porras", "Zúñiga", "Méndez", "Fallas", "Segura", "Murillo"]
MERCHANTS = {
    "groceries": ["SuperFresco", "MercaTico", "Abastos del Valle"],
    "restaurants": ["Soda La Esquina", "Pizzería Nonna Ficticia", "Café Volcán"],
    "fuel": ["Gasolinera Ruta 27", "ServiCentro Sabana"],
    "electronics": ["TecnoMundo Demo", "GadgetLand"],
    "travel": ["AeroFicticia", "HotelPlaya Demo"],
    "utilities": ["Electricidad Nacional Demo", "AguaPura SA"],
    "online": ["ShopOnline Demo", "StreamFlix Demo", "AppStore Demo"],
    "crypto": ["CryptoXchange Demo"],
    "jewelry": ["Joyería Oro Falso"],
}
CITIES = {"CR": ["San José", "Heredia", "Alajuela", "Cartago", "Liberia"], "PA": ["Panamá"],
          "US": ["Miami", "New York"], "MX": ["CDMX"], "ES": ["Madrid"], "NG": ["Lagos"], "RU": ["Moscú"]}

NOW = datetime.now(timezone.utc).replace(microsecond=0)
START = NOW - timedelta(days=DAYS)
tx_counter = 0


def tx_id() -> str:
    global tx_counter
    tx_counter += 1
    return f"TX-{tx_counter:010d}"


def local_dt(day: datetime, hour: int, minute: int = 0) -> datetime:
    d = day.astimezone(TZ).replace(hour=hour, minute=minute, second=rng.randint(0, 59))
    return d.astimezone(timezone.utc)


def make_customers():
    customers, accounts = [], []
    for i in range(1, N_CUSTOMERS + 1):
        cid = f"CUST-{i:06d}"
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)} {rng.choice(LAST)}"
        risk = rng.choices(["LOW", "MEDIUM", "HIGH"], [0.6, 0.3, 0.1])[0]
        segment = rng.choices(["RETAIL", "PYME", "CORPORATE"], [0.75, 0.2, 0.05])[0]
        customers.append((
            cid, name, f"9-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}",  # cédula ficticia (prefijo 9)
            f"cliente{i}@ejemplo.invalid", f"+506 0000-{i:04d}", "CR", segment, risk,
            START - timedelta(days=rng.randint(100, 2000)),
        ))
        for j in range(rng.choice([1, 1, 2])):
            aid = f"ACC-{len(accounts) + 1:06d}"
            accounts.append({
                "account_id": aid, "customer_id": cid, "risk": risk, "segment": segment,
                "account_number": f"CR00{rng.randint(10**15, 10**16 - 1)}",
                "account_type": rng.choice(["CHECKING", "SAVINGS", "CREDIT_CARD"]),
                "currency": "USD" if j else "CRC" if rng.random() < 0.3 else "USD",
                "opened_at": (START - timedelta(days=rng.randint(30, 1500))).date(),
            })
    return customers, accounts


def base_amount(acc) -> float:
    scale = {"RETAIL": 1, "PYME": 4, "CORPORATE": 12}[acc["segment"]]
    return round(rng.lognormvariate(3.4, 0.9) * scale, 2)  # mediana ~30 USD


def normal_tx(acc, ts, **over):
    cat = over.pop("category", rng.choice(list(MERCHANTS)[:7]))
    country = over.pop("country", "CR")
    row = dict(transaction_id=tx_id(), account_id=acc["account_id"], ts=ts,
               amount=over.pop("amount", min(base_amount(acc), 2500.0)), currency="USD",
               tx_type=rng.choice(["PURCHASE"] * 6 + ["TRANSFER", "PAYMENT", "WITHDRAWAL"]),
               channel=rng.choice(["POS", "POS", "ONLINE", "MOBILE", "ATM"]),
               merchant=rng.choice(MERCHANTS[cat]), category=cat, country=country,
               city=rng.choice(CITIES[country]), status="APPROVED")
    row.update(over)
    return row


def make_transactions(accounts):
    txs = []
    # --- actividad normal ---
    for acc in accounts:
        per_day = {"RETAIL": 1.2, "PYME": 2.5, "CORPORATE": 4}[acc["segment"]]
        for d in range(DAYS):
            day = START + timedelta(days=d)
            for _ in range(int(rng.expovariate(1 / per_day))):
                ts = local_dt(day, rng.randint(7, 21), rng.randint(0, 59))
                if ts < NOW:
                    txs.append(normal_tx(acc, ts, status="APPROVED" if rng.random() > 0.03 else "FAILED"))

    # --- escenarios sospechosos inyectados (se reparten en el período, varios recientes) ---
    victims = rng.sample(accounts, 24)

    def recent_day(max_back=25):
        return NOW - timedelta(days=rng.randint(0, max_back))

    for acc in victims[0:4]:   # 1. monto inusualmente alto
        txs.append(normal_tx(acc, local_dt(recent_day(), rng.randint(10, 18)),
                             amount=round(rng.uniform(8000, 25000), 2), category="electronics",
                             tx_type="PURCHASE", channel="ONLINE"))
    for acc in victims[4:8]:   # 2. ráfaga: muchas transacciones en poco tiempo
        t0 = local_dt(recent_day(), rng.randint(9, 20))
        for k in range(rng.randint(8, 12)):
            txs.append(normal_tx(acc, t0 + timedelta(minutes=k * rng.randint(2, 5)),
                                 amount=round(rng.uniform(40, 300), 2), category="online", channel="ONLINE"))
    for acc in victims[8:12]:  # 3. países distintos el mismo día
        day = recent_day()
        txs.append(normal_tx(acc, local_dt(day, 9), country="CR"))
        txs.append(normal_tx(acc, local_dt(day, 13), country=rng.choice(["NG", "RU", "ES"]),
                             amount=round(rng.uniform(500, 2500), 2), channel="POS"))
        txs.append(normal_tx(acc, local_dt(day, 18), country=rng.choice(["US", "MX"])))
    for acc in victims[12:16]:  # 4. madrugada
        for _ in range(rng.randint(2, 4)):
            txs.append(normal_tx(acc, local_dt(recent_day(), rng.randint(1, 4), rng.randint(0, 59)),
                                 amount=round(rng.uniform(200, 1500), 2), channel="ATM", tx_type="WITHDRAWAL",
                                 category="online"))
    for acc in victims[16:20]:  # 5. fallidas seguidas de aprobada
        t0 = local_dt(recent_day(), rng.randint(8, 22))
        for k in range(rng.randint(3, 5)):
            txs.append(normal_tx(acc, t0 + timedelta(minutes=k), status="FAILED",
                                 amount=round(rng.uniform(900, 1800), 2), channel="ONLINE", category="crypto"))
        txs.append(normal_tx(acc, t0 + timedelta(minutes=7), amount=round(rng.uniform(900, 1800), 2),
                             channel="ONLINE", category="crypto"))
    for acc in victims[20:24]:  # 6. actividad inusual para el nivel de riesgo (cliente LOW)
        acc["risk"] = "LOW"
        txs.append(normal_tx(acc, local_dt(recent_day(), rng.randint(9, 17)),
                             amount=round(rng.uniform(3500, 7000), 2), category="jewelry",
                             tx_type="TRANSFER", channel="BRANCH"))
    return [t for t in txs if t["ts"] <= NOW], {a["account_id"] for a in victims[20:24]}


def detect(txs, accounts):
    """Detector de reglas: marca transacciones sospechosas con motivos y puntaje."""
    acc_by_id = {a["account_id"]: a for a in accounts}
    by_acc = defaultdict(list)
    for t in txs:
        t["flag_reasons"] = []
        by_acc[t["account_id"]].append(t)
    for acc_id, items in by_acc.items():
        items.sort(key=lambda t: t["ts"])
        amounts = sorted(t["amount"] for t in items)
        median = amounts[len(amounts) // 2] if amounts else 0
        risk = acc_by_id[acc_id]["risk"]
        for i, t in enumerate(items):
            r = t["flag_reasons"]
            if t["amount"] >= 5000 or (median and t["amount"] > 20 * median and t["amount"] > 1000):
                r.append("HIGH_AMOUNT")
            window = [x for x in items if timedelta(0) <= t["ts"] - x["ts"] <= timedelta(hours=1)]
            if len(window) >= 6:
                r.append("VELOCITY_BURST")
            local_hour = t["ts"].astimezone(TZ).hour
            if 0 <= local_hour < 5:
                r.append("NIGHT_ACTIVITY")
            if t["status"] == "APPROVED":
                prev_failed = [x for x in items[max(0, i - 6):i]
                               if x["status"] == "FAILED" and t["ts"] - x["ts"] <= timedelta(minutes=30)]
                if len(prev_failed) >= 3:
                    r.append("FAILED_THEN_APPROVED")
            if risk == "LOW" and t["amount"] >= 3000:
                r.append("RISK_PROFILE_MISMATCH")
        # países distintos el mismo día (local)
        by_day = defaultdict(set)
        for t in items:
            by_day[t["ts"].astimezone(TZ).date()].add(t["country"])
        for t in items:
            if len(by_day[t["ts"].astimezone(TZ).date()]) >= 2 and t["country"] != "CR":
                t["flag_reasons"].append("MULTI_COUNTRY_SAME_DAY")
    weights = {"HIGH_AMOUNT": 40, "VELOCITY_BURST": 30, "NIGHT_ACTIVITY": 20, "FAILED_THEN_APPROVED": 45,
               "RISK_PROFILE_MISMATCH": 35, "MULTI_COUNTRY_SAME_DAY": 40}
    for t in txs:
        t["flag_reasons"] = sorted(set(t["flag_reasons"]))
        t["is_flagged"] = bool(t["flag_reasons"])
        t["risk_score"] = min(100, sum(weights[x] for x in t["flag_reasons"]) + rng.randint(0, 9))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    customers, accounts = make_customers()
    txs, low_override = make_transactions(accounts)
    customers = [c[:7] + ("LOW",) + c[8:] if any(a["customer_id"] == c[0] and a["account_id"] in low_override
                                                 for a in accounts) else c for c in customers]
    risk_by_customer = {c[0]: c[7] for c in customers}
    for a in accounts:
        a["risk"] = risk_by_customer[a["customer_id"]]
    detect(txs, accounts)

    with psycopg.connect(dsn("admin")) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM customers")
        if cur.fetchone()[0] and not args.reset:
            print("La BD ya tiene datos. Use --reset para regenerarlos.")
            return
        if args.reset:
            cur.execute("ALTER TABLE transactions DISABLE TRIGGER trg_tx_immutable")
            cur.execute("TRUNCATE fraud_cases, transactions, accounts, customers, mcp_audit_log CASCADE")
            cur.execute("ALTER TABLE transactions ENABLE TRIGGER trg_tx_immutable")
        cur.executemany("INSERT INTO customers VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)", customers)
        cur.executemany(
            "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_at) "
            "VALUES (%(account_id)s,%(customer_id)s,%(account_number)s,%(account_type)s,%(currency)s,%(opened_at)s)",
            accounts)
        cur.executemany(
            "INSERT INTO transactions (transaction_id, account_id, ts, amount, currency, tx_type, channel, merchant,"
            " category, country, city, status, is_flagged, flag_reasons, risk_score) VALUES "
            "(%(transaction_id)s,%(account_id)s,%(ts)s,%(amount)s,%(currency)s,%(tx_type)s,%(channel)s,%(merchant)s,"
            "%(category)s,%(country)s,%(city)s,%(status)s,%(is_flagged)s,%(flag_reasons)s,%(risk_score)s)", txs)
        # un par de casos de fraude previos para que la tabla no esté vacía
        flagged = [t for t in txs if t["risk_score"] >= 60][:3]
        for t in flagged:
            cur.execute("INSERT INTO fraud_cases (transaction_id, reason, severity, created_by, justification)"
                        " VALUES (%s,%s,'HIGH','seed','Caso histórico de ejemplo generado por el seed')",
                        (t["transaction_id"], "Revisión por " + ", ".join(t["flag_reasons"])))
        conn.commit()
    n_flag = sum(t["is_flagged"] for t in txs)
    print(f"OK: {len(customers)} clientes, {len(accounts)} cuentas, {len(txs)} transacciones "
          f"({n_flag} marcadas como sospechosas).")


if __name__ == "__main__":
    main()
