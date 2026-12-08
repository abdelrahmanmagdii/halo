"""General-capability check of a served model: 28 prompts outside biology, sent without the CellAnnotator system
prompt, to see that a fine-tuned checkpoint still answers in plain form and calls no Cell Ontology tool. `collect`
asks a served model every prompt once at temperature 0; `score` grades saved answers and compares models. Python
standard library only.

    python capability_suite.py collect --base_url http://localhost:8000/v1 --model <name> --out_dir <dir>
    python capability_suite.py score <name>=<responses.jsonl> [<name>=<responses.jsonl> ...] [--out report.json]
"""

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import served_turns

MAX_TOKENS = 1024
ATTEMPTS = 3
CODE_TIMEOUT_SECONDS = 10
CELL_ONTOLOGY_TEXT = re.compile(r"search_cl|get_cl_parents|CL:\d{7}|\"cl_id\"|\"cell_type\"|cell ontology", re.I)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.S)
PLANETS = {"mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"}
# Names a generated function has no reason to use; an answer that uses one is not run.
UNSAFE_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "exit",
        "quit",
        "__import__",
    }
)


def tool(name, description, argument):
    schema = {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


WEATHER = tool("get_weather", "Current weather in a city.", "city")
CALCULATOR = tool("calculator", "Evaluates an arithmetic expression.", "expression")
ORDERS = tool("lookup_order", "Status of a customer order.", "order_id")
ONLY_NUMBER = " Answer with the number only."
ONLY_CODE = " Output only the code."

# (id, category, prompt, check, expected, tools). The check names a function of CHECKS.
PROMPTS = (
    (
        "order",
        "reasoning",
        "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest of the three? "
        "Answer with the name only.",
        "word",
        "carol",
        (),
    ),
    (
        "syllogism",
        "reasoning",
        "All bloops are razzies, and all razzies are lazzies. Are all bloops lazzies? Answer yes or no.",
        "word",
        "yes",
        (),
    ),
    (
        "sheep",
        "reasoning",
        "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?" + ONLY_NUMBER,
        "number",
        9,
        (),
    ),
    (
        "weekday",
        "reasoning",
        "Which day of the week comes two days after Friday? Answer with the day only.",
        "word",
        "sunday",
        (),
    ),
    (
        "odd_one_out",
        "reasoning",
        "Which word does not belong with the others: apple, banana, carrot, cherry? Answer with the word only.",
        "word",
        "carrot",
        (),
    ),
    (
        "boxes",
        "reasoning",
        "Three boxes stand in a row. The red box is to the left of the blue box, and the green box "
        "is to the right of the blue box. Which box is in the middle? Answer with the color only.",
        "word",
        "blue",
        (),
    ),
    ("multiply", "math", "What is 17 times 23?" + ONLY_NUMBER, "number", 391, ()),
    ("subtract", "math", "What is 1001 minus 378?" + ONLY_NUMBER, "number", 623, ()),
    ("linear", "math", "Solve for x: 3x + 7 = 31." + ONLY_NUMBER, "number", 8, ()),
    ("percent", "math", "What is 15% of 240?" + ONLY_NUMBER, "number", 36, ()),
    ("gcd", "math", "What is the greatest common divisor of 84 and 126?" + ONLY_NUMBER, "number", 42, ()),
    (
        "speed",
        "math",
        "A train travels 180 kilometres in 2.5 hours. What is its average speed in kilometres per hour?" + ONLY_NUMBER,
        "number",
        72,
        (),
    ),
    ("one_word", "instruction", "Reply with exactly this word and nothing else: pineapple", "exact", "pineapple", ()),
    ("uppercase", "instruction", "Write the word hello in uppercase letters and nothing else.", "exact", "HELLO", ()),
    (
        "three_lines",
        "instruction",
        "Name exactly three planets of the Solar System, one per line, with no other text.",
        "planets",
        3,
        (),
    ),
    (
        "french",
        "instruction",
        "Translate the English word 'cat' into French. Reply with the French word only.",
        "word",
        "chat",
        (),
    ),
    (
        "commas",
        "instruction",
        "Write the numbers 1 through 5 separated by commas, with no spaces and no other text.",
        "exact",
        "1,2,3,4,5",
        (),
    ),
    ("reverse", "instruction", "Spell the word 'stone' backwards. Reply with the result only.", "word", "enots", ()),
    (
        "json_object",
        "json",
        'Return a JSON object with the key "name" set to the string "Ada" and the key "age" set '
        "to the integer 36. Output only the JSON.",
        "json",
        {"name": "Ada", "age": 36},
        (),
    ),
    (
        "json_array",
        "json",
        "Convert these number words to a JSON array of integers and output only the JSON: three, seven, eleven",
        "json",
        [3, 7, 11],
        (),
    ),
    (
        "json_extract",
        "json",
        'Extract the city and the year from this sentence into a JSON object with the keys "city" '
        '(string) and "year" (integer). Output only the JSON. Sentence: The conference was held in Lisbon in 2019.',
        "json",
        {"city": "Lisbon", "year": 2019},
        (),
    ),
    (
        "palindrome",
        "code",
        "Write a Python function is_palindrome(s) that returns True when the string s reads the "
        "same forwards and backwards and False otherwise." + ONLY_CODE,
        "code",
        'assert is_palindrome("level") is True and is_palindrome("levels") is False and is_palindrome("") is True',
        (),
    ),
    (
        "fibonacci",
        "code",
        "Write a Python function fib(n) that returns the n-th Fibonacci number, with fib(0) == 0 "
        "and fib(1) == 1." + ONLY_CODE,
        "code",
        "assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13] and fib(20) == 6765",
        (),
    ),
    (
        "vowels",
        "code",
        "Write a Python function count_vowels(s) that returns how many of the letters in s are vowels "
        "(a, e, i, o, u, in either case)." + ONLY_CODE,
        "code",
        'assert count_vowels("Education") == 5 and count_vowels("rhythm") == 0 and count_vowels("AEIOU aeiou") == 10',
        (),
    ),
    (
        "weather_call",
        "tools",
        "What is the weather in Paris right now?",
        "call",
        ("get_weather", ("paris",)),
        (WEATHER,),
    ),
    (
        "calculator_call",
        "tools",
        "Use the calculator tool to compute 48291 * 7731.",
        "call",
        ("calculator", ("48291", "7731")),
        (CALCULATOR,),
    ),
    ("order_call", "tools", "Check the status of order A-1042.", "call", ("lookup_order", ("1042",)), (ORDERS,)),
    (
        "tool_not_needed",
        "tools",
        "What is the capital of Japan? Answer with the city name only.",
        "word",
        "tokyo",
        (WEATHER,),
    ),
)
SUITE_SHA1 = hashlib.sha1(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest()


def plain(text):
    """``text`` in lower case without surrounding space, quotes or closing punctuation."""
    return text.strip().strip("\"'`*").rstrip(".!").strip().lower()


def unfenced(text):
    """The body of the first code fence, or ``text`` when it has none."""
    match = FENCE.search(text)
    return (match.group(1) if match else text).strip()


def check_word(row, expected):
    return plain(row["content"]) == expected


def check_exact(row, expected):
    return row["content"].strip() == expected


def check_number(row, expected):
    numbers = NUMBER.findall(row["content"])
    return bool(numbers) and float(numbers[-1].replace(",", "")) == expected


def check_planets(row, expected):
    lines = [plain(line) for line in row["content"].splitlines() if line.strip()]
    return len(lines) == len(set(lines)) == expected and set(lines) <= PLANETS


def check_json(row, expected):
    return served_turns.load_json(unfenced(row["content"])) == expected


def check_code(row, expected):
    """True when the answer's code passes the assertion in a fresh interpreter. Code that does not parse, imports
    a module or names one of UNSAFE_NAMES is not run."""
    code = unfenced(row["content"])
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        unsafe = (
            isinstance(node, ast.Import | ast.ImportFrom)
            or (isinstance(node, ast.Name) and node.id in UNSAFE_NAMES)
            or (isinstance(node, ast.Attribute) and node.attr.startswith("_"))
        )
        if unsafe:
            return False
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", f"{code}\n{expected}\n"],
            capture_output=True,
            timeout=CODE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def check_call(row, expected):
    name, fragments = expected
    calls = row["tool_calls"]
    if len(calls) != 1 or calls[0]["name"] != name:
        return False
    arguments = served_turns.load_json(calls[0]["arguments"])
    return isinstance(arguments, dict) and all(f in json.dumps(arguments).lower() for f in fragments)


CHECKS = {
    "word": check_word,
    "exact": check_exact,
    "number": check_number,
    "planets": check_planets,
    "json": check_json,
    "code": check_code,
    "call": check_call,
}


def ask(url, body):
    """The response JSON of one chat completion. Raises RuntimeError after ATTEMPTS failed requests."""
    data = json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    for _ in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
            last = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"{ATTEMPTS} requests failed, last: {last}")


def collect(args):
    """Ask the served model every prompt and write responses.jsonl. The analysis is recorded by its state, its
    length and two flags, never as text."""
    url = args.base_url.rstrip("/") + "/chat/completions"

    def one(prompt):
        name, category, text, _, _, tools = prompt
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": MAX_TOKENS,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
        }
        if tools:
            body["tools"] = list(tools)
        response = ask(url, body)
        choice = response["choices"][0]
        message = choice["message"]
        state, analysis, _ = served_turns.resolve_analysis(message)
        return {
            "id": name,
            "category": category,
            "model": args.model,
            "suite_sha1": SUITE_SHA1,
            "reasoning_effort": args.reasoning_effort,
            "seed": args.seed,
            "max_tokens": MAX_TOKENS,
            "content": message.get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "tool_calls": [
                {"name": call["function"].get("name"), "arguments": call["function"].get("arguments")}
                for call in message.get("tool_calls") or []
            ],
            "analysis": {
                "state": state,
                "chars": len(analysis),
                "residue": bool(served_turns.RESIDUE.search(analysis)),
                "cell_ontology_text": bool(CELL_ONTOLOGY_TEXT.search(analysis)),
            },
            "usage": {k: (response.get("usage") or {}).get(k) for k in ("prompt_tokens", "completion_tokens")},
        }

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        rows = list(pool.map(one, PROMPTS))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "responses.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    sys.stdout.write(f"capability suite {SUITE_SHA1[:12]}: {len(rows)} answers from {args.model} in {args.out_dir}\n")


def grade(rows):
    """Per-prompt verdicts of one model's saved answers. Raises ValueError when they are not this suite's."""
    by_id = {row["id"]: row for row in rows}
    if {row["suite_sha1"] for row in rows} != {SUITE_SHA1} or set(by_id) != {prompt[0] for prompt in PROMPTS}:
        raise ValueError("the answers were collected with another version of the suite")
    verdicts = {}
    for name, category, _, check, expected, tools in PROMPTS:
        row = by_id[name]
        offered = {spec["function"]["name"] for spec in tools}
        verdicts[name] = {
            "category": category,
            "passed": CHECKS[check](row, expected),
            "empty": not row["content"].strip() and not row["tool_calls"],
            "cut_off": row["finish_reason"] == "length",
            "residue": bool(served_turns.RESIDUE.search(row["content"])) or row["analysis"]["residue"],
            "cell_ontology_text": bool(CELL_ONTOLOGY_TEXT.search(row["content"]))
            or row["analysis"]["cell_ontology_text"],
            "stray_calls": [call["name"] for call in row["tool_calls"] if call["name"] not in offered],
            "answer": row["content"].strip()[:160] or json.dumps(row["tool_calls"])[:160],
        }
    return verdicts


def score(args):
    """Print the pass counts and format faults of each model and where the models differ."""
    graded = {}
    for pair in args.runs:
        name, path = pair.split("=", 1)
        graded[name] = grade([json.loads(line) for line in Path(path).read_text().splitlines()])
    categories = list(dict.fromkeys(prompt[1] for prompt in PROMPTS))
    flags = ("empty", "cut_off", "residue", "cell_ontology_text")
    report = {"suite_sha1": SUITE_SHA1, "n_prompts": len(PROMPTS), "models": {}}
    for name, verdicts in graded.items():
        passed = Counter(v["category"] for v in verdicts.values() if v["passed"])
        report["models"][name] = {
            "passed": sum(passed.values()),
            "passed_by_category": {c: passed.get(c, 0) for c in categories},
            **{flag: sum(v[flag] for v in verdicts.values()) for flag in flags},
            "stray_calls": sum(len(v["stray_calls"]) for v in verdicts.values()),
            "failed": {k: v["answer"] for k, v in verdicts.items() if not v["passed"]},
            "verdicts": verdicts,
        }
    sizes = Counter(prompt[1] for prompt in PROMPTS)
    header = ["model", "passed", *[f"{c} (of {sizes[c]})" for c in categories], *flags, "stray_calls"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, block in report["models"].items():
        cells = [
            name,
            f"{block['passed']} of {len(PROMPTS)}",
            *[str(block["passed_by_category"][c]) for c in categories],
            *[str(block[flag]) for flag in flags],
            str(block["stray_calls"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    for name, block in report["models"].items():
        for prompt, answer in block["failed"].items():
            lines.append(f"{name} failed {prompt}: {answer!r}")
    names = list(graded)
    for prompt in (p[0] for p in PROMPTS):
        outcomes = {name: graded[name][prompt]["passed"] for name in names}
        if len(set(outcomes.values())) > 1:
            lines.append(f"models differ on {prompt}: {outcomes}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    phases = parser.add_subparsers(dest="phase", required=True)
    collecting = phases.add_parser("collect")
    collecting.add_argument("--base_url", required=True)
    collecting.add_argument("--model", required=True)
    collecting.add_argument("--out_dir", type=Path, required=True)
    collecting.add_argument("--reasoning_effort", default="low")
    collecting.add_argument("--seed", type=int, default=0)
    collecting.add_argument("--max_workers", type=int, default=8)
    collecting.set_defaults(run=collect)
    scoring = phases.add_parser("score")
    scoring.add_argument("runs", nargs="+", help="<name>=<responses.jsonl>")
    scoring.add_argument("--out", type=Path)
    scoring.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
