"""Generate a synthetic, Olist-style e-commerce SQLite database. No downloads needed.

Tables (same column names as the public Olist dataset, so the project can later be
pointed at the real data):
    customers, products, orders, order_items

Built-in "stories" so demo questions return interesting answers:
    * health_beauty slowly declines in the last 6 months
    * computers_accessories grows steadily
    * Q4 (Nov-Dec) has a seasonal spike
    * deliveries to the north / north-east states are slower and more often late

Run:  python data/generate_data.py
"""

from __future__ import annotations

import random
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
N_CUSTOMERS = 3000
N_PRODUCTS = 400
N_ORDERS = 20000
START = datetime(2023, 1, 1)
END = datetime(2024, 12, 31)

# state -> (weight, extra delivery days)
STATES = {
    "SP": (40, 0), "RJ": (13, 1), "MG": (12, 1), "RS": (6, 2), "PR": (6, 2),
    "SC": (4, 2), "BA": (4, 5), "DF": (3, 2), "GO": (3, 3), "PE": (3, 6),
    "CE": (2, 6), "PA": (2, 8), "AM": (1, 10),
}
CITIES = {
    "SP": ["sao paulo", "campinas", "santos"], "RJ": ["rio de janeiro", "niteroi"],
    "MG": ["belo horizonte", "uberlandia"], "RS": ["porto alegre", "caxias do sul"],
    "PR": ["curitiba", "londrina"], "SC": ["florianopolis", "joinville"],
    "BA": ["salvador", "feira de santana"], "DF": ["brasilia"], "GO": ["goiania"],
    "PE": ["recife"], "CE": ["fortaleza"], "PA": ["belem"], "AM": ["manaus"],
}
# category -> (weight, min price, max price)
CATEGORIES = {
    "health_beauty": (14, 15, 180),
    "computers_accessories": (10, 20, 900),
    "bed_bath_table": (12, 25, 250),
    "sports_leisure": (9, 20, 400),
    "furniture_decor": (9, 40, 700),
    "housewares": (8, 15, 300),
    "watches_gifts": (7, 40, 800),
    "toys": (6, 10, 200),
    "auto": (5, 30, 600),
    "books": (3, 8, 90),
}

SCHEMA = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    customer_city TEXT,
    customer_state TEXT
);
CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    product_category_name TEXT,
    product_weight_g INTEGER
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT REFERENCES customers(customer_id),
    order_status TEXT,
    order_purchase_timestamp TEXT,
    order_delivered_customer_date TEXT,
    order_estimated_delivery_date TEXT
);
CREATE TABLE order_items (
    order_id TEXT REFERENCES orders(order_id),
    order_item_id INTEGER,
    product_id TEXT REFERENCES products(product_id),
    price REAL,
    freight_value REAL,
    PRIMARY KEY (order_id, order_item_id)
);
CREATE INDEX idx_orders_ts ON orders(order_purchase_timestamp);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_items_product ON order_items(product_id);
"""


def month_index(ts: datetime) -> int:
    return (ts.year - START.year) * 12 + ts.month - 1  # 0..23


def seasonal_weight(ts: datetime) -> float:
    """More orders later in time (business growth) and a Nov/Dec spike."""
    growth = 1.0 + 0.04 * month_index(ts)
    spike = 1.6 if ts.month in (11, 12) else 1.0
    return growth * spike


def category_weight(cat: str, ts: datetime) -> float:
    base = CATEGORIES[cat][0]
    m = month_index(ts)
    if cat == "health_beauty" and m >= 18:       # last 6 months: decline
        return base * max(0.35, 1 - 0.11 * (m - 17))
    if cat == "computers_accessories":
        return base * (1 + 0.03 * m)
    return base


def main(db_path: Path) -> None:
    rng = random.Random(SEED)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    state_names = list(STATES)
    state_weights = [STATES[s][0] for s in state_names]

    customers = []
    for i in range(N_CUSTOMERS):
        st = rng.choices(state_names, state_weights)[0]
        customers.append((f"c{i:05d}", rng.choice(CITIES[st]), st))

    cat_names = list(CATEGORIES)
    products = []
    products_by_cat: dict[str, list[tuple[str, float]]] = {c: [] for c in cat_names}
    for i in range(N_PRODUCTS):
        cat = rng.choices(cat_names, [CATEGORIES[c][0] for c in cat_names])[0]
        lo, hi = CATEGORIES[cat][1], CATEGORIES[cat][2]
        base_price = round(rng.uniform(lo, hi), 2)
        pid = f"p{i:04d}"
        products.append((pid, cat, rng.randint(100, 8000)))
        products_by_cat[cat].append((pid, base_price))
    for cat in cat_names:  # make sure every category has at least one product
        if not products_by_cat[cat]:
            pid = f"p{len(products):04d}"
            products.append((pid, cat, 500))
            products_by_cat[cat].append((pid, CATEGORIES[cat][1]))

    # Pre-compute order timestamps by weighted sampling over days.
    days = (END - START).days + 1
    day_list = [START + timedelta(days=d) for d in range(days)]
    day_weights = [seasonal_weight(d) for d in day_list]
    order_days = rng.choices(day_list, day_weights, k=N_ORDERS)
    order_days.sort()

    orders, items = [], []
    for n, day in enumerate(order_days):
        oid = f"o{n:06d}"
        cust = rng.choice(customers)
        ts = day + timedelta(seconds=rng.randint(0, 86399))
        extra = STATES[cust[2]][1]
        est_days = 10 + extra + rng.randint(0, 4)
        estimated = ts + timedelta(days=est_days)

        r = rng.random()
        if r < 0.025:
            status, delivered = "canceled", None
        elif r < 0.04 and (END - ts).days < 20:
            status, delivered = "shipped", None
        else:
            status = "delivered"
            # actual delivery: baseline + region delay + noise; north/north-east late more often
            actual = 7 + extra + rng.randint(-1, 7)
            if extra >= 5 and rng.random() < 0.25:
                actual += rng.randint(4, 12)
            delivered = ts + timedelta(days=max(2, actual))
        orders.append((
            oid, cust[0], status, ts.strftime("%Y-%m-%d %H:%M:%S"),
            delivered.strftime("%Y-%m-%d %H:%M:%S") if delivered else None,
            estimated.strftime("%Y-%m-%d %H:%M:%S"),
        ))

        n_items = rng.choices([1, 2, 3, 4], [70, 20, 7, 3])[0]
        cats = [c for c in cat_names if products_by_cat[c]]
        w = [category_weight(c, ts) for c in cats]
        for k in range(1, n_items + 1):
            cat = rng.choices(cats, w)[0]
            pid, base = rng.choice(products_by_cat[cat])
            price = round(base * rng.uniform(0.9, 1.15), 2)
            freight = round(8 + extra * 1.8 + rng.uniform(0, 12), 2)
            items.append((oid, k, pid, price, freight))

    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO customers VALUES (?,?,?)", customers)
    con.executemany("INSERT INTO products VALUES (?,?,?)", products)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
    con.commit()
    for t in ("customers", "products", "orders", "order_items"):
        count = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"{t:12s} {count:>7,d} rows")
    con.close()
    print(f"Database written to {db_path}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from analyst.config import DB_PATH

    main(DB_PATH)
