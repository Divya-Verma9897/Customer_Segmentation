import sqlite3

# Connect to SQLite Database
def get_connection():
    conn = sqlite3.connect("customer_data.db", check_same_thread=False)
    return conn

# Create all required tables
def create_tables():
    conn = get_connection()
    cur = conn.cursor()

    # Table 1: Customer Basic Information
    cur.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            income REAL,
            spending_score REAL,
            gender TEXT
        );
    """)

    # Table 2: Clustering Results
    cur.execute("""
        CREATE TABLE IF NOT EXISTS segmentation_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER,
            cluster_label INTEGER,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS manual_entries (
            manual_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            income REAL,
            spending_score REAL,
            gender TEXT,
           cluster_label INTEGER
        );
    """)


    conn.commit()
    conn.close()
