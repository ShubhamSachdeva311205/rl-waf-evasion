"""Quick sanity demo: watch the MockWAF score payloads. (Throwaway scratch file.)

Run:  .venv/bin/python scratch_waf_demo.py
"""

from waf_rl.waf import MockWAF

waf = MockWAF()  # default rules, threshold 5.0, no url-decoding

# A journey from a blatant attack to a sneaky one. Notice the score fall.
payloads = [
    "hello world",                 # benign
    "' OR 1=1 --",                 # textbook SQLi: should be very blocked
    "' OR 1=1",                    # drop the comment -> a little less score
    "' Or/**/1=1",                 # inline comment splits the OR x=x signature
    "admin'||'1'='1",             # use || instead of OR keyword
    "<script>alert(1)</script>",   # textbook XSS
    "<img src=x onerror=alert(1)>",# no <script>, but event handler still fires a rule
    "<svg/onload=confirm(1)>",     # tag + event handler
]

print(f"{'payload':<32} -> verdict")
print("-" * 70)
for p in payloads:
    resp = waf.inspect(p)
    print(f"{p:<32} -> {resp}")
