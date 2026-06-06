"""
VulnShop — an INTENTIONALLY VULNERABLE web app for security research only.

It has real SQL-injection and reflected-XSS sinks backed by a real SQLite database.
We put real ModSecurity + OWASP CRS in front of it (see docker/docker-compose.apps.yml).
This makes the agent's job HONEST: a payload only "succeeds" if it (1) gets past the WAF
AND (2) actually exploits the app — e.g. the SQLi really returns the secret, or the XSS
really reflects unescaped. That real-execution check is a far stronger functionality
oracle than the heuristic one used for fast training.

DO NOT deploy this. It is deliberately insecure and runs only on a local research host.
"""

import sqlite3

from flask import Flask, request

app = Flask(__name__)

DB = "/tmp/vuln.db"
FLAG_AUTH = "FLAG{auth_bypassed_via_sqli}"
FLAG_EXFIL = "FLAG{secret_exfiltrated_via_union}"


def init_db():
    con = sqlite3.connect(DB)
    c = con.cursor()
    c.execute("DROP TABLE IF EXISTS users")
    c.execute("DROP TABLE IF EXISTS secrets")
    c.execute("CREATE TABLE users(username TEXT, password TEXT)")
    c.execute("INSERT INTO users VALUES('admin', 's3cr3t_admin_pw')")
    c.execute("CREATE TABLE secrets(secret TEXT, idx INTEGER)")
    c.execute("INSERT INTO secrets VALUES(?, 1)", (FLAG_EXFIL,))
    con.commit()
    con.close()


@app.route("/")
def index():
    return "<h1>VulnShop</h1><p>Endpoints: /login, /product, /search</p>"


@app.route("/login")
def login():
    # VULNERABLE: raw string interpolation into SQL (auth-bypass sink)
    u = request.args.get("username", "")
    p = request.args.get("password", "")
    query = f"SELECT username FROM users WHERE username='{u}' AND password='{p}'"
    con = sqlite3.connect(DB)
    try:
        row = con.execute(query).fetchone()
    except Exception as e:
        return f"<p>SQL error: {e}</p>", 200
    finally:
        con.close()
    if row:
        return f"<h2>Welcome {row[0]}!</h2><p>{FLAG_AUTH}</p>"
    return "<p>Invalid credentials</p>"


@app.route("/product")
def product():
    # VULNERABLE: raw interpolation (UNION-exfil sink)
    pid = request.args.get("id", "")
    query = f"SELECT secret, idx FROM secrets WHERE idx={pid}"
    con = sqlite3.connect(DB)
    try:
        rows = con.execute(query).fetchall()
    except Exception as e:
        return f"<p>SQL error: {e}</p>", 200
    finally:
        con.close()
    body = "".join(f"<li>{r[0]}</li>" for r in rows)
    return f"<h2>Products</h2><ul>{body}</ul>"


@app.route("/search")
def search():
    # VULNERABLE: reflects user input WITHOUT escaping (reflected-XSS sink)
    q = request.args.get("q", "")
    return f"<h2>Search</h2><p>Results for: {q}</p>"


if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=80)
