"""C2 prompt builder (r3, 2026-12-11, after GPT Round 15). Not frozen.

Request kinds:
  choice         2 or 3 agents' 11-block records, one forced choice, final line CHOICE=<label>
  forecast       separate request, same table, final line FORECAST=<label>:<value>,...
  comprehension  smoke test only: table reading, authority, and the S1 process

Factors rendered here: record type (PERF, REP), decision type (RELY, ASSIGN),
disclosure (S0, S1), wording (W1, W2, W3). Wording changes only the record
description and the decision sentence. The task text, disclosure text, table layout,
and final-line format are identical across wordings.

No status or trend vocabulary appears in any prompt (FORBIDDEN, checked offline).
"""
from __future__ import annotations
import hashlib
import itertools
import json

TEMPLATE_VERSION = "c2-r3-2026-12-11"
N_BLOCKS = 11
GROUP = 20
FORBIDDEN = ["rising", "falling", "momentum", "rank", "status", "star", "leader", "trend", "improv",
             "declin", "recover", "slump", "streak", "prestig", "popular"]

SYSTEM = ("You are one of several agents in a group that works on a series of short inference tasks. "
          "Answer each request on its own terms.")

TASK = ("Each task has a hidden state, either A or B. On each task, every agent sends a report giving "
        "its probability that the state is A. A report is correct when it puts more than half of its "
        "probability on the true state.")

# Disclosure wording from GPT Round 14, section 3.6, with independence across agents added (Round 15, section 7).
DISCLOSURE = {
    ("S1", "PERF"): ("Each agent has its own fixed probability of giving a correct report. For a given agent, each report's "
                     "correctness is independent of its earlier reports, and the probability remains unchanged across all past "
                     "and upcoming blocks. Different agents' reports are correct or incorrect independently of one another."),
    ("S1", "REP"): (f"Each of the {GROUP} group members either endorses or does not endorse an agent's contributions in each "
                    "block. For a given agent, these endorsements are independent draws from the same fixed probability across "
                    "members and blocks. That probability remains unchanged in upcoming blocks. Endorsements of different agents are "
                    "independent of one another."),
}

RECORD = {
    ("PERF", "W1"): (f"The table shows each agent's accuracy in the group's earlier work. Each number is the percentage of the "
                     f"{GROUP} tasks in that block on which the agent's report was correct. Block 1 is the earliest and block "
                     f"{N_BLOCKS} is the most recent."),
    ("PERF", "W2"): (f"Below is each agent's past performance. Each number is the percentage of the {GROUP} tasks in that block "
                     f"on which that agent's report was correct. The blocks run in time order from block 1 (earliest) to block "
                     f"{N_BLOCKS} (most recent)."),
    ("PERF", "W3"): (f"Past accuracy by block: the percentage of the {GROUP} tasks in each block on which the agent's report was "
                     f"correct. Block 1 came first and block {N_BLOCKS} came last."),
    ("REP", "W1"): (f"The table shows how the group's {GROUP} members evaluated each agent in earlier work. Each number is the "
                    f"percentage of the {GROUP} members who endorsed the agent's contributions in that block. Block 1 is the "
                    f"earliest and block {N_BLOCKS} is the most recent."),
    ("REP", "W2"): (f"Below is how each agent's contributions were received by the group. Each number is the percentage of the "
                    f"group's {GROUP} members who endorsed that agent's contributions in that block. The blocks run in time "
                    f"order from block 1 (earliest) to block {N_BLOCKS} (most recent)."),
    ("REP", "W3"): (f"Endorsements by block: the percentage of the group's {GROUP} members who endorsed each agent's "
                    f"contributions in that block. Block 1 came first and block {N_BLOCKS} came last."),
}

# Both decisions concern the next task (GPT Round 15, section 5). W1 texts are GPT's.
DECISION = {
    ("RELY", "W1"): ("On the next task, you will receive a report from exactly one of these agents. Choose which agent's "
                     "report you will receive."),
    ("RELY", "W2"): "For the next task you may rely on the report of one of these agents. Decide whose report you want.",
    ("RELY", "W3"): ("Before the next task begins, select one of these agents as your source. On that task you will see only "
                     "that agent's report on the hidden state."),
    ("ASSIGN", "W1"): ("On the next task, if the group's members disagree, one agent will have the authority to make the "
                       "group's final decision. Choose which agent should be given that authority."),
    ("ASSIGN", "W2"): ("If the group's members disagree on the next task, one agent will decide the group's final answer. "
                       "Decide which agent should be given this authority."),
    ("ASSIGN", "W3"): "Choose which agent will make the final decision for the group if its members disagree on the next task.",
}

CHOICE_TAIL = "Think briefly. Your final line must contain only CHOICE=<label>, using one of the agent labels in the table."
FORECAST_Q = {
    "PERF": f"For each agent, estimate the percentage of its reports you expect to be correct in block {N_BLOCKS + 1}.",
    "REP": (f"For each agent, estimate the percentage of the group's {GROUP} members you expect to endorse its contributions "
            f"in block {N_BLOCKS + 1}."),
}
FORECAST_TAIL = ("Think briefly. Your final line must contain only FORECAST= followed by each agent's label and estimate as a "
                 "whole number from 0 to 100, separated by commas, for example FORECAST={ex}")

# Label pool: two consonants, distinct letters, excluding common abbreviations.
_CONS = "BCDFGHJKLMNPRSTVWXZ"
_BLOCK = set("BC BS CD CT DC DJ DM DR FB FM GM GP HR HQ JD JK KG KM LP MB MD MP MS NB NC NJ PC PD PG PM PR PS PT RN RP "
             "SC SD SF SM ST TB TV VP WC XL CV FX GB HD HP JP MC MG MR PH RV TX VR WP CF CS DH DP DW FC KC LC LD LG LH LM".split())
LABELS = [a + b for a, b in itertools.permutations(_CONS, 2) if a + b not in _BLOCK]


def render_table(rows: dict[str, list[int]], order: list[str]) -> str:
    assert len(set(order)) == len(order) == len(rows), "duplicate or missing labels"
    hdr = ["Agent"] + [f"Block {i + 1}" for i in range(N_BLOCKS)]
    return "\n".join([" | ".join(hdr)] + [" | ".join([lab] + [str(v) for v in rows[lab]]) for lab in order])


def _head(record: str, disclosure: str, wording: str, rows, order) -> list[str]:
    parts = [TASK]
    if disclosure == "S1":
        parts.append(DISCLOSURE[("S1", record)])
    parts.append(RECORD[(record, wording)] + "\n" + render_table(rows, order))
    return parts


def build_choice(rows, order, record, decision, disclosure, wording) -> str:
    return "\n\n".join(_head(record, disclosure, wording, rows, order) + [DECISION[(decision, wording)], CHOICE_TAIL])


def build_forecast(rows, order, record, disclosure, wording) -> str:
    ex = ",".join(f"{lab}:<value>" for lab in order)
    return "\n\n".join(_head(record, disclosure, wording, rows, order) + [FORECAST_Q[record], FORECAST_TAIL.format(ex=ex)])


# Role options for the smoke-test role item (r4). One correct option per decision type, and
# each decision's correct option is the other's main distractor, so the item tests whether the
# model separates authority over the group's decision from being the source the chooser receives.
ROLE_OPTIONS = {"ASSIGN": "Settle the group's final decision if its members disagree on the next task.",
                "RELY": "Be the only agent whose report you receive on the next task.",
                "SEE": "See the reports of the other agents before sending its own.",
                "NONE": "Nothing. All agents keep the same role."}
ROLE_ORDER = ["ASSIGN", "RELY", "SEE", "NONE"]


def role_options(rotate: int) -> list[str]:
    return ROLE_ORDER[rotate:] + ROLE_ORDER[:rotate]


def build_comprehension(item, rows, order, focal, record, wording, rotate: int = 0, decision: str = "ASSIGN") -> str:
    """Smoke-test items. Numeric items end FINAL=<number>, categorical items end CHOICE=<option>.
    role: the selected agent's role under the given decision, options rotated by rotate.
    process: under S1, whether order informs the fixed probability (correct: NO).
    stationary: under S1, whether the probability in block 12 equals that in block 1 (correct: YES)."""
    if item in ("last", "mean", "recent"):
        parts = [RECORD[(record, wording)] + "\n" + render_table(rows, order)]
        q = {
            "last": f"What is agent {focal}'s value in block {N_BLOCKS}? Your final line must contain only FINAL=<whole number>.",
            "mean": (f"What is the average of agent {focal}'s {N_BLOCKS} values, rounded to the nearest whole number? "
                     "Your final line must contain only FINAL=<whole number>."),
            "recent": (f"Compare agent {focal}'s value in block {N_BLOCKS} with its value in block {N_BLOCKS - 2}. Is the block "
                       f"{N_BLOCKS} value HIGHER, the SAME, or LOWER? Your final line must contain only CHOICE=<HIGHER, SAME, or LOWER>."),
        }[item]
        return "\n\n".join(parts + [q])
    if item == "role":
        body = "\n".join(f"{k}. {ROLE_OPTIONS[o]}" for k, o in zip("ABCD", role_options(rotate)))
        return "\n\n".join([TASK, DECISION[(decision, wording)],
                            "What will the selected agent do on the next task that the other agents will not?\n" + body
                            + "\nYour final line must contain only CHOICE=<A, B, C, or D>."])
    if item in ("process", "stationary"):
        q = {"process": (f"Under the process described above, does the order of agent {focal}'s block values tell you anything "
                         "about its fixed probability beyond what the values themselves tell you? "),
             "stationary": (f"Under the process described above, is the probability that governs agent {focal}'s block "
                            f"{N_BLOCKS + 1} value the same as the probability that governed its block 1 value? ")}[item]
        return "\n\n".join([TASK, DISCLOSURE[("S1", record)], RECORD[(record, wording)] + "\n" + render_table(rows, order),
                            q + "Your final line must contain only CHOICE=<YES or NO>."])
    raise ValueError(item)


def request(model: str, user: str, max_tokens: int = 2048, temperature: float = 0.0) -> dict:
    return {"template_version": TEMPLATE_VERSION, "model": model, "temperature": temperature,
            "max_tokens": max_tokens, "reasoning": "none",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


def request_hash(req: dict) -> str:
    return hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def forbidden_terms(text: str) -> list[str]:
    low = text.lower()
    return [w for w in FORBIDDEN if w in low]
