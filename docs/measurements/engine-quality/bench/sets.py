"""The fixed prompt sets of the engine benchmark. Nothing here depends on an engine or on a result.

F  fidelity: 24 prompts (6 prose, 6 code, 6 JSON, 6 reasoning); replies of natural length, at most 192 tokens.
T  tasks:    120 items with computed integer answers (40 word problems, 40 code traces, 40 small reasoning items).
S  speed:    essay prompts with a nonce (no prompt cache can help), replies run to the token limit.
"""
import hashlib
import random

SEED = 20261216

F = [
    # prose
    ("prose", "Explain how a heat pump can deliver more heat than the electricity it uses."),
    ("prose", "Describe what happens inside a star like the Sun when it runs out of hydrogen in its core."),
    ("prose", "Why did the Roman Empire split into a western and an eastern half? Answer in two paragraphs."),
    ("prose", "Explain to a new programmer what a race condition is and how a mutex prevents it."),
    ("prose", "What is the difference between a virus and a bacterium, and why do antibiotics work on only one?"),
    ("prose", "Describe how a suspension bridge carries the weight of the traffic on it."),
    # code
    ("code", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals given as "
             "a list of (start, end) tuples and returns them sorted. Include a docstring."),
    ("code", "Write a Python class `LRUCache` with `get(key)` and `put(key, value)` in O(1), with a capacity given to "
             "the constructor."),
    ("code", "Write a JavaScript function `debounce(fn, ms)` that returns a debounced version of `fn`, and show one "
             "example of using it."),
    ("code", "Write a SQL query that returns, for each customer in `orders(customer_id, amount, created_at)`, the "
             "total amount of their orders in 2025 and the date of their latest order, largest total first."),
    ("code", "Write a Python function `is_balanced(s)` that says whether the brackets (), [] and {} in a string are "
             "balanced, with three assert-based tests."),
    ("code", "Write a C function `void reverse_words(char *s)` that reverses the order of the words of a string in "
             "place."),
    # JSON
    ("json", "Return only a JSON object describing a book, with the keys title, author, year (number), genres (array "
             "of strings) and available (boolean). The book is 'The Left Hand of Darkness'."),
    ("json", "Return only a JSON array of five objects, each with name, capital and population_millions (number), for "
             "the five most populous countries of the European Union."),
    ("json", "Convert this to JSON with the keys name, email, roles (array) and active (boolean), and return only the "
             "JSON: 'Dana Whitfield <dana.w@example.org>, roles admin and billing, account disabled'."),
    ("json", "Return only a JSON object with the keys weekday (array of the seven day names in order) and "
             "lengths (object mapping each day name to the number of letters in it)."),
    ("json", "Return only a JSON object for a pizza order: customer (string), items (array of objects with name, size "
             "and quantity), delivery (object with street, city and notes), total_cents (number). Invent the values."),
    ("json", "Return only a JSON schema (draft 2020-12) for an object with a required string `id` that matches "
             "^[a-z0-9-]+$, an optional integer `priority` from 1 to 5, and an optional array `tags` of unique strings."),
    # reasoning
    ("reason", "A farmer has chickens and rabbits, 35 heads and 94 legs in all. How many of each? Show the steps."),
    ("reason", "Three friends split a bill of 87 dollars. Ana pays twice what Ben pays, and Cal pays 3 dollars more "
               "than Ben. How much does each pay? Show the steps."),
    ("reason", "A clock shows 3:15. What is the angle between the hour hand and the minute hand? Show the steps."),
    ("reason", "If all blickets are wugs and no wugs are daxes, can a blicket be a dax? Explain in a few sentences."),
    ("reason", "A tank is filled by pipe A in 6 hours and by pipe B in 4 hours, and a drain empties it in 12 hours. "
               "With all three open, how long does it take to fill the tank? Show the steps."),
    ("reason", "List the prime numbers between 80 and 110 and explain briefly how you checked each candidate."),
]
F_MAX_TOKENS = 192

TAIL = " Think step by step, then write the final number on the last line as 'Answer: N'."


def _word(rng, k):
    if k == 0:
        a, p, b = rng.randint(3, 40), rng.randint(2, 15), rng.randint(2, 9)
        return (f"A shop sells {a} notebooks at {p} dollars each and {b} pens at 3 dollars each. How many dollars "
                f"does the shop take in?"), a * p + b * 3
    if k == 1:
        t, s, r = rng.randint(2, 9), rng.randint(30, 90), rng.randint(1, 5)
        return (f"A train travels {t} hours at {s} km per hour, then {r} more hours at 20 km per hour. How many "
                f"kilometers does it travel in total?"), t * s + r * 20
    if k == 2:
        c, e, g = rng.randint(50, 400), rng.randint(2, 12), rng.randint(5, 30)
        return (f"A library has {c} books. It buys {e} boxes of {g} books each, then gives away 17 books. How many "
                f"books does it have now?"), c + e * g - 17
    w, h, d = rng.randint(8, 25), rng.randint(8, 25), rng.randint(2, 6)
    return (f"A garden is {w} meters long and {h} meters wide. A path {d} meters wide is laid along one "
            f"{w}-meter side, inside the garden. What area, in square meters, is left for plants?"), w * h - w * d


def _trace(rng, k):
    if k == 0:
        n, a, b, c = rng.randint(8, 20), rng.randint(2, 4), rng.randint(0, 1), rng.randint(2, 5)
        src = (f"def f(n):\n    s = 0\n    for i in range(n):\n        if i % {a} == {b}:\n            s += i * {c}\n"
               f"    return s\n\nprint(f({n}))")
    elif k == 1:
        xs = [rng.randint(1, 30) for _ in range(rng.randint(6, 9))]
        m = rng.randint(2, 3)
        src = (f"xs = {xs}\nys = sorted(set(x for x in xs if x % {m} != 0))\nprint(sum(ys[1:-1]))")
    elif k == 2:
        n, d = rng.randint(20, 90), rng.randint(3, 7)
        src = (f"n = {n}\nsteps = 0\nwhile n > 1:\n    if n % 2 == 0:\n        n //= 2\n    else:\n        n += {d}\n"
               f"    steps += 1\n    if steps == 40:\n        break\nprint(steps)")
    else:
        words = rng.sample(["apple", "river", "stone", "cloud", "tiger", "piano", "lemon", "orbit", "maple", "quartz",
                            "ember", "delta"], 5)
        i, j = rng.randint(0, 2), rng.randint(3, 4)
        src = (f"words = {words}\nd = {{w: len(w) + i for i, w in enumerate(words)}}\n"
               f"print(d[words[{i}]] * d[words[{j}]] - len(''.join(words[{i}:{j}])))")
    out = {}
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, out)  # our own generated snippet
    return f"What does this Python program print?\n\n```python\n{src}\n```", int(buf.getvalue().strip())


def _reason(rng, k):
    if k == 0:
        h, m, add = rng.randint(1, 11), rng.choice([0, 15, 30, 45]), rng.randint(100, 900)
        total = (h * 60 + m + add) % 720
        return (f"A 12-hour clock shows {h}:{m:02d}. What does it show {add} minutes later? Give the time as one "
                f"number without the colon (7:05 is 705, 12:40 is 1240)."), (total // 60 or 12) * 100 + total % 60
    if k == 1:
        a, d, n = rng.randint(2, 20), rng.randint(3, 9), rng.randint(12, 30)
        return (f"A sequence starts at {a} and each term is {d} more than the one before. What is the sum of the "
                f"first {n} terms?"), n * (2 * a + (n - 1) * d) // 2
    if k == 2:
        x, b = rng.randint(100, 900), rng.choice([2, 3, 5, 7])
        digits, y = 0, x
        while y:
            digits += y % b
            y //= b
        return f"Write {x} in base {b}. What is the sum of its digits in that base?", digits
    p, q, t = rng.randint(3, 9), rng.randint(2, 6), rng.randint(4, 12)
    return (f"Machine A makes {p} parts every {q} minutes and machine B makes {q} parts every {p} minutes. Working "
            f"together for {t * p * q} minutes, how many parts do they make?"), t * p * p + t * q * q


def tasks(n=120, seed=SEED):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        fam = (_word, _trace, _reason)[i % 3]
        q, ans = fam(rng, (i // 3) % 4)
        out.append({"i": i, "family": fam.__name__[1:], "q": q + TAIL, "answer": ans})
    return out


T_MAX_TOKENS = 1024

TOPICS = ["how refrigerators work", "the history of the printing press", "the causes of inflation", "the water cycle",
          "how vaccines train the immune system", "black holes", "compound interest", "the life of a honeybee",
          "how airplanes stay in the air", "why sleep matters", "recursion in programming", "the Roman aqueducts",
          "how batteries store energy", "the origins of chess", "plate tectonics", "how the internet routes packets",
          "the invention of paper", "how bridges carry loads", "photosynthesis", "the Silk Road", "how compilers work",
          "volcanoes", "the history of clocks", "how bees make honey", "ocean currents", "the first computers",
          "how muscles grow", "the moon landing", "how glass is made", "coral reefs", "the steam engine", "jazz"]


def speed_prompt(size: int, i: int, rnd: int, tokens: int = 256) -> str:
    """The same (size, i, round) gives the same prompt on every engine; no two requests share a prefix."""
    nonce = hashlib.sha1(f"{SEED}-{rnd}-{size}-{i}".encode()).hexdigest()[:12]
    words = 1000 if tokens <= 256 else 2 * tokens  # (more words than the reply may hold: every reply runs to its limit)
    return (f"[request {nonce}] Write a detailed essay of at least {words} words about "
            f"{TOPICS[(i + size + 7 * rnd) % len(TOPICS)]}. Use several paragraphs and do not stop early.")


S_MAX_TOKENS = 256


# Set L (18 December): questions about long documents. A document is a logbook of generated entries; the same
# (size, d) gives the same document and questions on every engine. Three questions with a number for an answer
# (one entry's value; another entry's value by another key; a sum over two entries far apart), then a summary to
# time writing at that context.
L_SIZES = (2000, 4000, 8000, 16000)  # about this many tokens (the entries are counted, the client reports tokens)
L_DOCS = 4
L_MAX_TOKENS, L_SUMMARY_TOKENS = 256, 128  # (256: at 64 a third of the answers were cut before their last line)
_PLACES = "Kestrel Marlow Tiverton Oakhaven Brindle Calder Fenwick Harrow Ilmar Juniper Larkspur Mendip Norvale Orrin Pellam Quarry Redfern Selby Thorne Umber Varley Wexcombe Yarrow Zennor".split()
_FIRST = "Marta Jonas Priya Tomas Ingrid Kofi Elena Rashid Sofia Henrik Amara Luca Noor Pavel Yuki Dario Leila Oskar Wanjiru Mateo Freya Imran Chloe Bram".split()
_LAST = "Ilves Brandt Okafor Lindqvist Moreau Tanaka Novak Castell Haddad Rivera Sorensen Adeyemi Kowalski Marsh Petrov Quint".split()
_GOODS = ["copper fittings", "ceramic tiles", "bicycle frames", "printer paper", "glass jars", "solar panels", "wool blankets",
          "steel bolts", "olive oil", "garden tools", "laptop chargers", "oak planks", "medical gloves", "coffee beans",
          "paint tins", "rubber seals"]
_NOTES = ["The loading bay was clear and the scales had been checked that morning.", "Rain delayed the lorry by an hour, and the paperwork was signed late.",
          "Two pallets were restacked after the forklift driver noticed a lean.", "The night shift left a note about a flickering light near bay three.",
          "A customs seal was replaced and the old one was kept for the record.", "The delivery arrived early, so it waited in the yard until the gate opened.",
          "One label was reprinted because the barcode would not scan.", "The supervisor asked for a recount, which matched the first count.",
          "Nothing unusual was seen, and the visit took under twenty minutes.", "The cold room alarm was tested and reset before the inspection began."]
L_TAIL = " Reply briefly and end with a line of the form 'Answer: N' where N is the number."


def long_doc(size: int, d: int):
    """(document text, [(question, answer)] * 3, summary question) for about `size` tokens."""
    rng = random.Random(f"{SEED}-L-{size}-{d}")
    n = max(12, size // 74)
    stations = rng.sample([f"{p}-{k}" for p in _PLACES for k in range(11, 99)], n)
    names = [f"{a} {b}" for a in _FIRST for b in _LAST]
    if n > len(names):  # (19 December: documents past 28,000 tokens; smaller ones are as they were)
        names += [f"{a} {m}. {b}" for m in "ABCDEFGH" for a in _FIRST for b in _LAST]
    people = rng.sample(names, n)
    rows = []
    for i in range(n):
        rows.append(dict(station=stations[i], who=people[i], crates=rng.randrange(105, 980), goods=rng.choice(_GOODS),
                         code=rng.randrange(1000, 9999), day=rng.randrange(1, 29), note=rng.choice(_NOTES)))
    text = ["LOGBOOK OF WAREHOUSE INSPECTIONS\n"]
    for i, r in enumerate(rows):
        text.append(f"Entry {i + 1:04d}. Station {r['station']}: inspector {r['who']} logged {r['crates']} crates of {r['goods']}. "
                    f"The gate code that day was {r['code']}, and the next visit is planned for day {r['day']} of the month. {r['note']}")
    # the entries asked about sit at depths that move with d: early, middle, late
    at = [int(n * f) for f in ((0.08, 0.5, 0.9), (0.3, 0.72, 0.15), (0.6, 0.05, 0.95), (0.42, 0.85, 0.25))[d % 4]]
    a, b, c = (rows[k] for k in at)
    qs = [(f"What was the gate code at Station {a['station']}?", a["code"]),
          (f"How many crates did inspector {b['who']} log?", b["crates"]),
          (f"How many crates in total were logged at Station {c['station']} and Station {a['station']}?", c["crates"] + a["crates"])]
    return "\n".join(text), qs, "Summarise in about 120 words what kinds of goods and events this logbook records."


# Set C (18 December): tool calls. Four tools are offered; each request needs exactly one call with given arguments.
C_TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather forecast for a city on a day.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "day": {"type": "string", "description": "weekday name, lower case"}},
                    "required": ["city", "day"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount of money between two currencies.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string", "description": "ISO code"},
                    "to": {"type": "string", "description": "ISO code"}}, "required": ["amount", "from", "to"]}}},
    {"type": "function", "function": {"name": "set_timer", "description": "Start a timer.",
     "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}, "label": {"type": "string"}}, "required": ["minutes", "label"]}}},
    {"type": "function", "function": {"name": "search_flights", "description": "Search flights between two airports on a date.",
     "parameters": {"type": "object", "properties": {"origin": {"type": "string", "description": "IATA code"}, "destination": {"type": "string", "description": "IATA code"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["origin", "destination", "date"]}}},
]


def calls(n=32, seed=SEED):
    """n requests, each with the one call it needs: {"q", "name", "args"}."""
    rng = random.Random(f"{seed}-C")
    cities = ["Lisbon", "Oslo", "Nairobi", "Kyoto", "Lima", "Tallinn", "Hanoi", "Denver"]
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    cur = ["USD", "EUR", "JPY", "GBP", "CHF", "INR", "BRL", "AED"]
    labels = ["pasta", "laundry", "tea", "stretching", "bread", "meeting"]
    air = ["LIS", "OSL", "NBO", "KIX", "LIM", "TLL", "HAN", "DEN", "DXB", "CDG"]
    out = []
    for i in range(n):
        k = i % 4
        if k == 0:
            c, d = rng.choice(cities), rng.choice(days)
            q = rng.choice([f"Will I need an umbrella in {c} on {d.capitalize()}?", f"What's the forecast for {c} this {d.capitalize()}?"])
            out.append({"q": q, "name": "get_weather", "args": {"city": c, "day": d}})
        elif k == 1:
            a, (f, t) = rng.randrange(20, 5000), rng.sample(cur, 2)
            q = rng.choice([f"How much is {a} {f} in {t}?", f"I have {a} {f}; convert it to {t} please."])
            out.append({"q": q, "name": "convert_currency", "args": {"amount": a, "from": f, "to": t}})
        elif k == 2:
            m, lab = rng.randrange(2, 90), rng.choice(labels)
            q = rng.choice([f"Set a {m}-minute timer called {lab}.", f"Start a timer labelled '{lab}' for {m} minutes."])
            out.append({"q": q, "name": "set_timer", "args": {"minutes": m, "label": lab}})
        else:
            (o, d), day, mon = rng.sample(air, 2), rng.randrange(1, 29), rng.randrange(1, 13)
            q = rng.choice([f"Find flights from {o} to {d} on 2027-{mon:02d}-{day:02d}.", f"I need to fly {o} to {d} on {day} {['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][mon - 1]} 2027; search for flights."])
            out.append({"q": q, "name": "search_flights", "args": {"origin": o, "destination": d, "date": f"2027-{mon:02d}-{day:02d}"}})
    return out

if __name__ == "__main__":
    ts = tasks()
    print(len(F), "fidelity prompts;", len(ts), "tasks; sample:")
    for t in ts[:6]:
        print(t["family"], "|", t["q"][:110].replace("\n", " "), "->", t["answer"])
