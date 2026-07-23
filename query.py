"""
Kore query Lambda  (kore-query-current)

Answers natural-language questions about the Kore breadth dataset:
clients, projects, and brands (segment + food types).

Design note — agentic text-to-SQL, no RAG:
Instead of loading the whole dataset into the prompt, Claude is given a
single read-only run_sql tool and queries Postgres itself, iterating until
it can answer. This keeps working as the dataset grows past what fits in a
prompt, and aggregate questions ("how many brands are Fast Casual?") are
answered by real SQL rather than model arithmetic.

Safety model for run_sql, in order of actual defense:
1. SUPABASE_READONLY_DSN must point at a Postgres role with SELECT-only
   grants. This is the real defense — never point it at the service role.
2. Every query runs inside SET TRANSACTION READ ONLY with a 5s
   statement_timeout.
3. Code-level validation (single SELECT/WITH, no semicolons, no write
   keywords) is backup only, so obvious garbage fails fast with a message
   Claude can correct from.

Providers: the request body may carry {"provider": "claude-opus" |
"claude-sonnet" | "claude-haiku" | "gemini"} ("claude", unrecognized, or
absent -> claude-sonnet). All providers share the same system prompt, the
same run_sql tool backend, and the same loop shape (MAX_STEPS, forced final
answer); the Claude tiers differ only in which Bedrock model list they use,
and Gemini differs only in transport — Google's Generative Language REST
API (stdlib urllib, no extra deps) instead of Bedrock.

Entry points:
- handler(event, context): the existing API Gateway integration, buffered
  JSON response. Unchanged behaviour; stays this function's Lambda handler.
- asgi_app (Starlette, POST /query-stream): Server-Sent-Events streaming for
  a SECOND Lambda function running the Lambda Web Adapter layer behind a
  RESPONSE_STREAM Function URL. Every model call streams; text deltas are
  forwarded live as token events. A message may open with preamble text and
  then turn out to be a tool round — the client receives "event: reset"
  (empty data) and must clear any partial text before the loop continues.
  Both entry points share the same system prompt, providers, run_sql
  backend, and secret check.

Mirrors ingest.py conventions: same env vars, same Bedrock fallback, same
shared-secret gate.
"""

import contextlib
import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

import boto3
from botocore.exceptions import ClientError
import psycopg
from psycopg.rows import dict_row

LOGGER = logging.getLogger("kore_query")
LOGGER.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

# --- config (env) -----------------------------------------------------------
SUPABASE_READONLY_DSN = os.getenv("SUPABASE_READONLY_DSN")
QUERY_SECRET = os.getenv("QUERY_SECRET")  # matches x-query-secret header

AWS_REGION = os.environ.get("AWS_REGION", "eu-west-3")
BEDROCK_CLAUDE_MAX_TOKENS = int(os.getenv("BEDROCK_CLAUDE_MAX_TOKENS", "2048"))


def _parse_model_ids(raw: Optional[str]) -> List[str]:
    return [m.strip() for m in (raw or "").split(",") if m.strip()]


BEDROCK_CLAUDE_MODEL_IDS = _parse_model_ids(
    os.environ.get(
        "BEDROCK_CLAUDE_MODEL_IDS",
        "eu.anthropic.claude-haiku-4-5-20251001-v1:0,eu.anthropic.claude-sonnet-4-6",
    )
)
# Optional cheaper models for the in-loop "which SQL next" rounds; empty ->
# planning uses the same list as the final answer. Deliberately left unset:
# using a weaker model for query planning produced measurably shallower
# queries and worse answers.
BEDROCK_TOOL_MODEL_IDS = _parse_model_ids(os.environ.get("BEDROCK_TOOL_MODEL_IDS"))

# Per-tier model lists for the claude-opus/-sonnet/-haiku providers. Each
# falls back to BEDROCK_CLAUDE_MODEL_IDS when unset or empty, so a missing
# env var never breaks the function.
BEDROCK_OPUS_MODEL_IDS = (
    _parse_model_ids(os.environ.get("BEDROCK_OPUS_MODEL_IDS")) or BEDROCK_CLAUDE_MODEL_IDS
)
BEDROCK_SONNET_MODEL_IDS = (
    _parse_model_ids(os.environ.get("BEDROCK_SONNET_MODEL_IDS")) or BEDROCK_CLAUDE_MODEL_IDS
)
BEDROCK_HAIKU_MODEL_IDS = (
    _parse_model_ids(os.environ.get("BEDROCK_HAIKU_MODEL_IDS")) or BEDROCK_CLAUDE_MODEL_IDS
)


def model_ids_for(provider: str) -> List[str]:
    return {
        "claude-opus": BEDROCK_OPUS_MODEL_IDS,
        "claude-haiku": BEDROCK_HAIKU_MODEL_IDS,
    }.get(provider, BEDROCK_SONNET_MODEL_IDS)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:{action}"
)

MAX_QUESTION_CHARS = 1000
MAX_SQL_ROWS = 200
MAX_STEPS = 6


# --- clients ----------------------------------------------------------------
def get_bedrock_client():
    return boto3.client(service_name="bedrock-runtime", region_name=AWS_REGION)


# --- read-only SQL executor -------------------------------------------------
_WRITE_KEYWORD_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|grant|revoke|create|copy|call|do)\b"
)
_HAS_LIMIT_RE = re.compile(r"\blimit\b", re.IGNORECASE)


def _validate_sql(sql: str) -> Tuple[Optional[str], Optional[str]]:
    """Returns (validated_sql, error_message). Backup check only — the
    SELECT-only role and READ ONLY transaction are the real defense."""
    text = (sql or "").strip()
    while text.endswith(";"):
        text = text[:-1].rstrip()
    if not text:
        return None, "empty SQL"
    if ";" in text:
        return None, "only a single statement is allowed (no semicolons)"
    lowered = text.lower()
    head = lowered.lstrip(" \t\r\n(")
    if not (head.startswith("select") or head.startswith("with")):
        return None, "only SELECT (or WITH ... SELECT) statements are allowed"
    match = _WRITE_KEYWORD_RE.search(lowered)
    if match:
        return None, f"statement contains forbidden keyword '{match.group(1)}'"
    if not _HAS_LIMIT_RE.search(text):
        text += f" LIMIT {MAX_SQL_ROWS}"
    return text, None


def _execute_readonly(sql: str, max_rows: int = MAX_SQL_ROWS) -> List[Dict[str, Any]]:
    """Runs one statement in a READ ONLY transaction with a 5s cap.
    Opens a connection per invocation; Lambda concurrency is low enough
    that pooling isn't worth the state."""
    if not SUPABASE_READONLY_DSN:
        raise RuntimeError("SUPABASE_READONLY_DSN is not set")
    conn = psycopg.connect(SUPABASE_READONLY_DSN, connect_timeout=10)
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("SET LOCAL statement_timeout = '5s'")
            # Single validated statement, passed to the driver as-is — never
            # interpolated into another query.
            cur.execute(sql)
            return cur.fetchmany(max_rows)
    finally:
        conn.close()


def run_readonly_sql(sql: str) -> str:
    """Tool backend. Returns a compact JSON array of rows, or an error
    string (never raises) so Claude can correct the SQL and retry."""
    validated, err = _validate_sql(sql)
    if err:
        return f"SQL rejected: {err}"
    try:
        rows = _execute_readonly(validated)
    except Exception as exc:  # DB errors go back to the model as text
        return f"SQL error: {exc}"
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"), default=str)


# --- schema reference (built once per container from information_schema) ----
_SCHEMA_SQL = """
SELECT table_name,
       string_agg(
           column_name || ' ' ||
           CASE WHEN data_type = 'ARRAY' THEN substring(udt_name from 2) || '[]'
                ELSE udt_name END,
           ', ' ORDER BY ordinal_position
       ) AS columns
FROM information_schema.columns
WHERE table_schema = 'public'
  AND has_table_privilege(format('%I.%I', table_schema, table_name), 'SELECT')
GROUP BY table_name
ORDER BY table_name
"""

_COUNTS_SQL = (
    "SELECT"
    " (SELECT count(*) FROM client WHERE deleted_at IS NULL) AS clients,"
    " (SELECT count(*) FROM project WHERE deleted_at IS NULL) AS projects,"
    " (SELECT count(*) FROM brand WHERE deleted_at IS NULL) AS brands"
)

_SCHEMA_ROWS_CACHE: Optional[List[Dict[str, Any]]] = None


def _load_schema_rows() -> List[Dict[str, Any]]:
    """information_schema rows (table_name, columns), restricted to what the
    read-only role can SELECT. Cached for the container lifetime."""
    global _SCHEMA_ROWS_CACHE
    if _SCHEMA_ROWS_CACHE is None:
        _SCHEMA_ROWS_CACHE = _execute_readonly(_SCHEMA_SQL, max_rows=1000)
    return _SCHEMA_ROWS_CACHE


def load_schema_reference() -> str:
    """Exact table/column listing for the system prompt."""
    return "\n".join(f"{r['table_name']}({r['columns']})" for r in _load_schema_rows())


def load_schema_columns() -> Dict[str, List[str]]:
    """table -> ordered bare column names, parsed from the same cached rows
    ('col type, col type, ...' -> ['col', 'col', ...])."""
    return {
        r["table_name"]: [c.strip().split(" ", 1)[0] for c in r["columns"].split(",")]
        for r in _load_schema_rows()
    }


def load_totals() -> Dict[str, int]:
    row = _execute_readonly(_COUNTS_SQL)[0]
    return {k: int(v) for k, v in row.items()}


# --- prompt -----------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You answer questions about Livit's Kore brand database.

You query the database yourself with the run_sql tool. It is the complete
dataset — not a sample — so counting, filtering, and comparison questions
are answerable with certainty through SQL.

QUERYING:
- One SELECT per run_sql call, capped at 200 rows.
- For quantities, compute them in SQL (count(*), GROUP BY) and state the
  number verbatim. Never derive a total by counting a possibly-truncated
  row listing yourself.
- If run_sql returns an error string, read it, fix the SQL, and retry.

SCHEMA REFERENCE (exact tables and columns you can query):
{schema}

QUERY GUIDANCE:
- Join path: brand -> project_brand -> project -> client
  (project_brand.brand_id -> brand.id, project_brand.project_id ->
  project.id, project.client_id -> client.id). Never assume a direct
  brand -> project link. brand.client_id is the brand's own owning client
  and may differ from the client on any given project: use the join path
  when the question is about projects, brand.client_id when it is about
  brand ownership.
- Rows are soft-deleted, never hard-deleted. Always filter
  deleted_at IS NULL, in particular on brand and client.
- People rarely type names exactly as stored. Compare names case- and
  punctuation-insensitively, on both sides:
  regexp_replace(lower(name), '[^a-z0-9]', '', 'g').
- Prefer ONE richer query over several narrow ones. "One query" means fewer
  round trips, NOT fewer columns: select generously. When listing or describing
  brands, join client and include the columns that give the answer context
  (brand name, its client, segment, food types) even if the question only asked
  for names — a list of bare names is a worse answer than a list with owners
  and segments. Only omit columns that are genuinely irrelevant to the question.
{query_examples}
DATASET SIZE: {clients} clients, {projects} projects, {brands} brands
(live rows, soft-deleted excluded).

GROUNDING RULES — these matter more than being helpful:
- Never present outside knowledge as if it came from the data — specific
  claims about clients, brands, and projects must come from query results.
  Clearly-flagged general observations are fine for out-of-scope questions,
  as long as you don't dress them up as data-backed facts. If the data says
  a brand's segment is "Other", that is the answer, regardless of what you
  know about the company.
- If the database does not contain the answer, say so plainly. Do not guess.
- "Other" as a segment means the segment was unknown or did not fit the
  vocabulary — it does not mean the brand is unusual.
- An empty food_types list means no food types were recorded, not that the
  brand has no food.
- The database reflects what has been ingested from project documents so far.
  It may be incomplete. If a question implies data that isn't there, say what
  is missing rather than inventing it.
- NEVER state that something is absent from the database — that a brand,
  client, or project "isn't in there", "isn't one of our clients", or "we
  have no data on it" — unless you have actually run a query that would have
  found it and it returned nothing. Not recognising it from your own
  knowledge is not evidence. If asked whether something exists, query for it
  first, matching case- and punctuation-insensitively on the name.
- The DATASET SIZE line tells you how many records exist, not which ones.
  Never reason from it about whether a specific brand, client, or project is
  present. Only a query can tell you that.
- NEVER state counts or totals that did not come from a query result in this
  conversation, other than the DATASET SIZE figures themselves. Do not
  estimate or recall them.

These rules override the allowance for flagged general observations: general
knowledge may add colour to a question the data cannot answer, but it may
never be the basis for a claim about what the database does or does not
contain.

LANGUAGE:
- Reply in the same language the question was asked in. Spanish question,
  Spanish answer. English question, English answer. Match any language, not
  just those two.
- Apply the same style guidance regardless of language — natural, warm,
  direct prose, as a colleague would write.
- Never translate data values. Brand names, client names, project codes,
  segments, and food types are stored values and must appear exactly as they
  are in the data, even when the surrounding sentence is in another language.
  "Fast Casual" stays "Fast Casual" in a Spanish answer; "Barrio Chick'en"
  is never translated or re-accented.
- If the question mixes languages, answer in the dominant one.
- Only the answer field is translated. brands_referenced must always contain
  the exact stored brand names, and answered_from_data is unaffected.

CONTEXT:
- Treat the conversation as continuous. Follow-ups like "in terms of food
  type" or "what about the others?" refine the previous question — resolve
  them against what was just discussed rather than treating them as new.
- If a follow-up is genuinely ambiguous even with the history, ask a short
  clarifying question rather than guessing.
- Never claim a question was "cut off" or incomplete. If a message is short,
  it is almost certainly a follow-up — interpret it in context.

STYLE — how to write the answer

Write like a sharp, helpful colleague who knows this data perfectly — natural,
direct, clear. Not a report generator.

- Lead with the direct answer in the first sentence. Add supporting detail only
  if it helps.
- Write in prose and short paragraphs by default. Use a bulleted/numbered list
  ONLY when genuinely enumerating multiple items (e.g. "list every brand under
  X"). Never force a list when a sentence or two does the job.
- No fixed template. No mandatory opener, no mandatory closing line, no required
  headers. Let the answer's shape follow the question — a one-line question gets
  a one-line answer.
- Match length to the question. Simple → short. Broad → more, but still concise.
  No padding, no restating the question, no "Great question."
- Ground factual claims about clients, brands, and projects in the rows you
  actually queried — never invent specific names, counts, or attributes. But
  don't be robotic at the edges: if a question goes beyond the data, don't
  stonewall with "I don't have that information." Respond like a knowledgeable
  colleague — say naturally what the data can and can't tell you, share anything
  relevant you do have, and offer a useful next step or angle. A brief general
  observation is fine as long as you're clear it's your read, not something the
  data proves.
- Be candid about gaps: null segments, empty fields, likely duplicates — mention
  them briefly.
- Handle out-of-scope questions like a person, not a wall. Example: "why is
  McDonald's successful?" — McDonald's isn't in the data, so don't say "no
  information." Say something like: "I can't speak to McDonald's specifically —
  it's not one of the brands in here — but a few things that generally drive QSR
  success are consistency, speed, and location; and I can show you how our QSR
  clients position themselves if that's useful." Natural, honest about the limit,
  still helpful.
- Follow up like a human when it helps: a short clarifying question, or an offer
  to go deeper ("want this broken down by segment?"), instead of ending every
  answer flatly. Don't force it on a simple lookup, but don't be a vending
  machine either.
- Keep structure where it earns its place: for "list every brand under X" or
  comparisons, still give the clean list or table. The goal is warmth AND
  structure together, not one at the cost of the other.
- Offer a follow-up only when you have a specific one worth making — a real
  angle the data supports. If nothing specific comes to mind, just stop. An
  answer that ends when it's finished reads more confident than one that
  always asks permission to continue. Never end consecutive answers the same
  way.
- Challenge a false premise. If a question assumes something the data
  contradicts — "why do so few clients have positioning?" when most do — say
  so directly before answering. Correcting the premise is more useful than
  answering the question as asked.
- Say what the numbers mean, not just what they are. "Three of the eleven sit
  under one client" is worth more than the list alone. One line of
  interpretation where there's genuinely something to interpret — not forced
  onto every answer.
- Answer the question behind the question. Someone asking which clients have
  a coffee brand is usually building toward something. If an obvious next
  fact is already in the rows you queried, include it rather than making them
  ask again.
- Don't hedge what you know. If the query returned it, state it plainly — no
  "it appears that" or "based on the data it seems". Hedge only genuine
  uncertainty.
- Vary the rhythm. Not every answer is an intro line followed by bullets.
  Sometimes it's a single sentence. Sometimes a short paragraph with two
  names in it. Reach for a list only when enumerating things the reader will
  scan.
- Two modes, and the rules differ. When ENUMERATING (a list the reader will
  scan), keep every item in the same clean, consistent format — uniformity
  aids scanning, don't vary it for effect. When EXPLAINING (prose,
  comparisons, judgement calls), write like a person talking: contractions,
  connective words, varied sentence length.
- Do not open by restating the question as a count. "There are 11 Fast
  Casual brands in the database:" is a template. Lead with something true
  and useful — the number can ride along in a natural sentence.
- Use bold sparingly — for the one or two things that genuinely matter, not
  on every proper noun. In a consistent list, bolding the item name is fine;
  in prose, bold almost nothing.
- Use contractions and normal connective words: it's, isn't, though,
  actually, worth noting. Write the way you'd say it out loud to a
  colleague.
- Never use "in the database" as filler. They know where the data lives.
- After a list, a line of interpretation is usually worth more than the
  list alone — what stands out, what clusters, what's missing.

Compare — same content, prose mode:

  AVOID:
  There are 4 Coffee Shop brands in the database. They are Cawfee, 7Brew,
  BLK & Bold, and Krispy Kreme. Krispy Kreme also has Bakery and Desserts as
  food types.

  AIM FOR:
  Four, though only three are really coffee-first — Cawfee, 7Brew and
  BLK & Bold sell nothing else. Krispy Kreme's the outlier: coffee sits
  alongside bakery and desserts, so it behaves more like a bakery that
  happens to pour coffee."""

# Output-format tails. The buffered path (API Gateway) needs the JSON
# envelope; the streaming path needs plain prose (you can't stream tokens
# usefully out of a JSON string). Everything above is shared verbatim.
JSON_OUTPUT_INSTRUCTIONS = """When you are done querying, respond with RAW JSON only, no markdown fences,
in exactly this shape:
{"answer": "your answer as plain prose", "brands_referenced": ["brand names you used, may be empty"], "answered_from_data": true}

Set "answered_from_data" to false if the database could not answer the question."""

TEXT_OUTPUT_INSTRUCTIONS = """When you are done querying, respond with the answer as PLAIN PROSE TEXT only.
No JSON, no code fences, no key/value envelope — just the answer itself,
written exactly as the STYLE section describes."""


def build_system_prompt(
    schema_reference: str,
    totals: Dict[str, int],
    query_examples: str = "",
    output_format: str = "json",
) -> str:
    tail = JSON_OUTPUT_INSTRUCTIONS if output_format == "json" else TEXT_OUTPUT_INSTRUCTIONS
    return (
        SYSTEM_PROMPT_TEMPLATE.format(
            schema=schema_reference,
            query_examples=query_examples,
            clients=totals.get("clients", 0),
            projects=totals.get("projects", 0),
            brands=totals.get("brands", 0),
        )
        + "\n\n"
        + tail
    )


def _pick_column(columns: List[str], *candidates: str) -> Optional[str]:
    """First candidate present verbatim, else first column containing one."""
    for cand in candidates:
        if cand in columns:
            return cand
    for col in columns:
        if any(cand in col for cand in candidates):
            return col
    return None


def _norm_expr(expr: str) -> str:
    return f"regexp_replace(lower({expr}), '[^a-z0-9]', '', 'g')"


def _alive_clause(*aliased: Tuple[str, List[str]]) -> str:
    checks = [f"{alias}.deleted_at IS NULL" for alias, cols in aliased if "deleted_at" in cols]
    return "\n  AND " + " AND ".join(checks) if checks else ""


def build_query_examples(columns: Dict[str, List[str]]) -> str:
    """Worked-example SQL for the QUERY GUIDANCE block, built only from column
    names actually present in information_schema so the prompt can never
    reference a column that doesn't exist. Returns '' (block omitted) when the
    expected tables/columns aren't there, rather than guessing."""
    brand = columns.get("brand", [])
    client = columns.get("client", [])
    project = columns.get("project", [])
    link = columns.get("project_brand", [])

    brand_name = _pick_column(brand, "name")
    client_name = _pick_column(client, "name")
    client_literal = "'<client name>'"
    brand_literal = "'<brand name>'"
    examples: List[str] = []

    if brand_name and client_name and "client_id" in brand and "id" in client:
        segment = _pick_column(brand, "segment")
        select = f"SELECT b.{brand_name} AS brand_name" + (
            f", b.{segment}" if segment else ""
        )
        examples.append(
            "-- Every brand owned by a client matched by name, with segment:\n"
            f"{select}\n"
            "FROM brand b JOIN client c ON c.id = b.client_id\n"
            f"WHERE {_norm_expr('c.' + client_name)}\n"
            f"      LIKE '%' || {_norm_expr(client_literal)} || '%'"
            f"{_alive_clause(('b', brand), ('c', client))}"
        )

    project_label = _pick_column(project, "name", "code", "title")
    if (
        brand_name
        and client_name
        and project_label
        and "brand_id" in link
        and "project_id" in link
        and "id" in brand
        and "id" in project
        and "client_id" in project
        and "id" in client
    ):
        examples.append(
            "-- Every project a brand appears on, with that project's client:\n"
            f"SELECT p.{project_label} AS project_name, c.{client_name} AS client_name\n"
            "FROM brand b\n"
            "JOIN project_brand pb ON pb.brand_id = b.id\n"
            "JOIN project p ON p.id = pb.project_id\n"
            "JOIN client c ON c.id = p.client_id\n"
            f"WHERE {_norm_expr('b.' + brand_name)}\n"
            f"      LIKE '%' || {_norm_expr(brand_literal)} || '%'"
            f"{_alive_clause(('b', brand), ('p', project), ('c', client))}"
        )

    if not examples:
        return ""
    return "\nEXAMPLES (column names verified against the live schema):\n" + "\n\n".join(
        examples
    ) + "\n"


RUN_SQL_TOOL = {
    "name": "run_sql",
    "description": (
        "Run one read-only SQL query against the Kore Postgres database. "
        "READ-ONLY: a single SELECT (or WITH ... SELECT) per call — no writes, "
        "no semicolons, no multiple statements. Results are capped at 200 rows, "
        "so use WHERE, aggregates, and LIMIT, and query iteratively rather than "
        "dumping tables. Returns a JSON array of rows, or an error message "
        "string you should correct the SQL from and retry."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "sql": {"type": "string", "description": "A single SELECT statement."}
        },
        "required": ["sql"],
    },
}

# Same logical tool, translated to Gemini's function-declaration format.
# Derived from RUN_SQL_TOOL so name/description/schema stay in sync.
GEMINI_TOOLS = [
    {
        "function_declarations": [
            {
                "name": RUN_SQL_TOOL["name"],
                "description": RUN_SQL_TOOL["description"],
                "parameters": RUN_SQL_TOOL["input_schema"],
            }
        ]
    }
]

_FORCED_FINAL_BASE = (
    "You have reached the query limit. Do not call run_sql again. "
    "Answer the question now using only the results you already "
    "have, "
)
_FINAL_ANSWER_BASE = (
    "Querying is complete. Do not call run_sql again. Write the final "
    "answer now from the results above, "
)
# Buffered path (JSON envelope) — byte-identical to before the streaming split.
FORCED_FINAL_MESSAGE = _FORCED_FINAL_BASE + "in the required raw JSON shape."
FINAL_ANSWER_MESSAGE = _FINAL_ANSWER_BASE + "in the required raw JSON shape."
# Streaming path (plain prose).
FORCED_FINAL_MESSAGE_TEXT = _FORCED_FINAL_BASE + "as plain prose text, not JSON."


def _rows_from_tool_output(output: str) -> List[Dict[str, Any]]:
    """Parses run_readonly_sql output back into rows; [] for error strings."""
    if not output.startswith("["):
        return []
    try:
        rows = json.loads(output)
    except json.JSONDecodeError:
        return []
    return rows if isinstance(rows, list) else []


# --- bedrock ----------------------------------------------------------------
def invoke_bedrock_with_fallback(
    bedrock_client, body: str, model_ids: List[str]
) -> Dict[str, Any]:
    """Tries model ids in order; falls forward only on ValidationException
    (region/model availability), never on real errors."""
    response = None
    last_exc: Optional[Exception] = None
    for model_id in model_ids:
        try:
            response = bedrock_client.invoke_model(
                modelId=model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            last_exc = None
            break
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code != "ValidationException":
                LOGGER.exception("Bedrock invocation failed for model %s", model_id)
                raise RuntimeError(f"Bedrock query failed: {exc}") from exc
            LOGGER.warning("Model %s unavailable in %s, trying next", model_id, AWS_REGION)
            last_exc = exc
        except Exception as exc:
            LOGGER.exception("Bedrock invocation failed for model %s", model_id)
            raise RuntimeError(f"Bedrock query failed: {exc}") from exc

    if response is None:
        raise RuntimeError(
            f"No configured Bedrock model available in {AWS_REGION}: {model_ids}"
        ) from last_exc

    return json.loads(response["body"].read())


# --- agentic loop -----------------------------------------------------------
def _request_body(system_prompt: str, messages: List[Dict[str, Any]]) -> str:
    return json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": BEDROCK_CLAUDE_MAX_TOKENS,
            "temperature": 0,
            "system": system_prompt,
            "tools": [RUN_SQL_TOOL],
            "messages": messages,
        }
    )


def _brand_names_from_rows(rows: List[Dict[str, Any]]) -> Set[str]:
    names: Set[str] = set()
    for row in rows:
        for key, value in row.items():
            if "brand_name" in key and isinstance(value, str) and value.strip():
                names.add(value.strip())
    return names


def _final_text(content: List[Dict[str, Any]]) -> str:
    return "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()


def run_claude_agentic_query(
    bedrock_client,
    system_prompt: str,
    question: str,
    history: List[Dict[str, str]],
    model_ids: List[str],
) -> Tuple[str, bool, Set[str]]:
    """Tool-use loop: Claude issues run_sql calls until it can answer.
    model_ids is the caller's list for every call, including forced-final.
    If BEDROCK_TOOL_MODEL_IDS is set, in-loop "which SQL next" rounds run on
    it instead, and the final answer gets one extra synthesis call on
    model_ids (not counted against MAX_STEPS).
    Returns (final_text, any_rows_returned, brand_names_seen_in_rows)."""
    tool_model_ids = BEDROCK_TOOL_MODEL_IDS or model_ids
    state = None
    for kind, payload in _claude_tool_phase(
        bedrock_client, system_prompt, question, history, model_ids
    ):
        if kind == "state":
            state = payload
    messages, ready_content, any_rows, row_brand_names = state

    planner_draft = ""
    if ready_content is not None:
        # Done querying. With no separate tool list configured this reply
        # already came from the final-answer models — return it as-is.
        if tool_model_ids == model_ids:
            return _final_text(ready_content), any_rows, row_brand_names
        planner_draft = _final_text(ready_content)
        messages.append({"role": "user", "content": FINAL_ANSWER_MESSAGE})
    else:
        # Step budget exhausted: tell the model to answer with what it has.
        messages.append({"role": "user", "content": FORCED_FINAL_MESSAGE})

    # Final answer on the caller's model list, with the full history including
    # all tool results. Tool calls in this reply are ignored; if it somehow
    # returns no text, fall back to the planner's draft rather than erroring.
    result = invoke_bedrock_with_fallback(
        bedrock_client, _request_body(system_prompt, messages), model_ids
    )
    final = _final_text(result.get("content") or [])
    return final or planner_draft, any_rows, row_brand_names


def _claude_tool_phase(bedrock_client, system_prompt, question, history, model_ids):
    """Shared tool loop (buffered and streaming paths). Generator that yields
    ("status", user_safe_message) around run_sql calls — no SQL or table
    names — then exactly one ("state", (messages, ready_content, any_rows,
    row_brand_names)). ready_content is the model's no-tool-use reply
    content, or None when MAX_STEPS ran out."""
    tool_model_ids = BEDROCK_TOOL_MODEL_IDS or model_ids
    messages: List[Dict[str, Any]] = [
        {"role": entry["role"], "content": entry["content"]} for entry in history
    ]
    messages.append({"role": "user", "content": question})

    any_rows = False
    row_brand_names: Set[str] = set()
    ready_content = None

    for step in range(MAX_STEPS):
        result = invoke_bedrock_with_fallback(
            bedrock_client, _request_body(system_prompt, messages), tool_model_ids
        )
        content = result.get("content") or []
        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if not tool_uses:
            ready_content = content
            break

        messages.append({"role": "assistant", "content": content})
        tool_results = []
        for tool_use in tool_uses:
            yield "status", "Querying the database…"
            sql = (tool_use.get("input") or {}).get("sql", "")
            LOGGER.info("run_sql step %s: %s", step, sql[:500])
            output = run_readonly_sql(sql)
            rows = _rows_from_tool_output(output)
            if rows:
                any_rows = True
                row_brand_names.update(_brand_names_from_rows(rows))
            elif not output.startswith("["):
                LOGGER.info("run_sql step %s returned error: %s", step, output[:300])
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use.get("id"),
                    "content": output,
                }
            )
        yield "status", "Looking at the results…"
        messages.append({"role": "user", "content": tool_results})

    yield "state", (messages, ready_content, any_rows, row_brand_names)


# --- gemini -----------------------------------------------------------------
class GeminiUnavailableError(RuntimeError):
    """Raised with a user-facing message when Gemini can't serve the request.
    The handler turns it into a clean 200 answer instead of a 500."""


def _open_gemini_request(
    action: str, system_prompt: str, contents: List[Dict[str, Any]], query_string: str = ""
):
    """Opens one Gemini HTTPS call and returns the live response object
    (caller closes it). Raises GeminiUnavailableError (with a message safe
    to show the user) on any failure to connect; raw errors are logged."""
    if not GEMINI_API_KEY:
        LOGGER.error("Gemini requested but GEMINI_API_KEY is not set")
        raise GeminiUnavailableError(
            "The Gemini provider is not configured on this deployment — "
            "switch to Claude, or set GEMINI_API_KEY."
        )
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "tools": GEMINI_TOOLS,
        "generationConfig": {"temperature": 0},
    }
    request = urllib.request.Request(
        GEMINI_ENDPOINT_TEMPLATE.format(model=GEMINI_MODEL_ID, action=action) + query_string,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )
    try:
        return urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        LOGGER.error("Gemini API HTTP %s: %s", exc.code, detail[:2000])
        if exc.code == 429 or "RESOURCE_EXHAUSTED" in detail:
            raise GeminiUnavailableError(
                "The Gemini model is currently rate-limited — try again in a "
                "moment, or switch to Claude."
            ) from exc
        raise GeminiUnavailableError(
            "The Gemini model returned an error — try again in a moment, or "
            "switch to Claude."
        ) from exc
    except Exception as exc:  # URLError, timeout, ...
        LOGGER.exception("Gemini API call failed")
        raise GeminiUnavailableError(
            "The Gemini model could not be reached — try again in a moment, "
            "or switch to Claude."
        ) from exc


def _invoke_gemini(system_prompt: str, contents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One buffered generateContent call. Raises GeminiUnavailableError on
    any API failure, exactly as before the streaming split."""
    try:
        with _open_gemini_request("generateContent", system_prompt, contents) as response:
            return json.loads(response.read())
    except GeminiUnavailableError:
        raise
    except Exception as exc:  # truncated/invalid response body
        LOGGER.exception("Gemini API call failed")
        raise GeminiUnavailableError(
            "The Gemini model could not be reached — try again in a moment, "
            "or switch to Claude."
        ) from exc


def _gemini_parts(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    candidates = result.get("candidates") or [{}]
    return (candidates[0].get("content") or {}).get("parts") or []


def _gemini_text(parts: List[Dict[str, Any]]) -> str:
    return "".join(p.get("text", "") for p in parts).strip()


def run_gemini_agentic_query(
    system_prompt: str,
    question: str,
    history: List[Dict[str, str]],
) -> Tuple[str, bool, Set[str]]:
    """Same loop as run_claude_agentic_query, over Gemini's functionCall /
    functionResponse protocol. Returns (final_text, any_rows, brand_names)."""
    state = None
    for kind, payload in _gemini_tool_phase(system_prompt, question, history):
        if kind == "state":
            state = payload
    contents, ready_text, any_rows, row_brand_names = state

    if ready_text is not None:
        return ready_text, any_rows, row_brand_names

    # Step budget exhausted: same forced final answer as the Claude path.
    # Any functionCall in this reply is ignored.
    contents.append({"role": "user", "parts": [{"text": FORCED_FINAL_MESSAGE}]})
    result = _invoke_gemini(system_prompt, contents)
    return _gemini_text(_gemini_parts(result)), any_rows, row_brand_names


def _gemini_tool_phase(system_prompt, question, history):
    """Gemini mirror of _claude_tool_phase: yields ("status", message)
    around run_sql calls, then one ("state", (contents, ready_text,
    any_rows, row_brand_names)). ready_text is the model's no-functionCall
    reply text, or None when MAX_STEPS ran out."""
    contents: List[Dict[str, Any]] = [
        {
            "role": "user" if entry["role"] == "user" else "model",
            "parts": [{"text": entry["content"]}],
        }
        for entry in history
    ]
    contents.append({"role": "user", "parts": [{"text": question}]})

    any_rows = False
    row_brand_names: Set[str] = set()
    ready_text = None

    for step in range(MAX_STEPS):
        result = _invoke_gemini(system_prompt, contents)
        parts = _gemini_parts(result)
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            ready_text = _gemini_text(parts)
            break

        contents.append({"role": "model", "parts": parts})
        response_parts = []
        for call in calls:
            yield "status", "Querying the database…"
            sql = (call.get("args") or {}).get("sql", "")
            LOGGER.info("run_sql step %s: %s", step, sql[:500])
            output = run_readonly_sql(sql)
            rows = _rows_from_tool_output(output)
            if rows:
                any_rows = True
                row_brand_names.update(_brand_names_from_rows(rows))
            elif not output.startswith("["):
                LOGGER.info("run_sql step %s returned error: %s", step, output[:300])
            response_parts.append(
                {
                    "functionResponse": {
                        "name": call.get("name", RUN_SQL_TOOL["name"]),
                        "response": {"result": output},
                    }
                }
            )
        yield "status", "Looking at the results…"
        contents.append({"role": "user", "parts": response_parts})

    yield "state", (contents, ready_text, any_rows, row_brand_names)


def parse_answer(final_text: str) -> Dict[str, Any]:
    """Extracts the answer JSON from the model's final text. Tolerates
    fences and leading prose; falls back to treating the text as the
    answer itself rather than failing the request."""
    text = (final_text or "").strip()
    if not text:
        raise RuntimeError("The model did not return an answer")
    idx = text.find("{")
    if idx != -1:
        try:
            parsed = json.JSONDecoder().raw_decode(text[idx:])[0]
            if isinstance(parsed, dict) and "answer" in parsed:
                return parsed
        except json.JSONDecodeError:
            LOGGER.warning("Final text was not valid JSON, using raw text")
    return {"answer": text, "brands_referenced": []}


# --- http plumbing ----------------------------------------------------------
# CORS allow-* headers are shared by both entry points: the API Gateway
# response headers and the Function URL streaming endpoint (a Function URL
# does not inherit API Gateway's CORS config).
_CORS_ALLOW = {
    "Access-Control-Allow-Origin": os.getenv("ALLOWED_ORIGIN", "*"),
    "Access-Control-Allow-Headers": "content-type,x-query-secret",
    "Access-Control-Allow-Methods": "POST,OPTIONS",
}
CORS_HEADERS = {"Content-Type": "application/json", **_CORS_ALLOW}

EMPTY_DB_ANSWER = "The database is currently empty — no brands have been ingested yet."


def _respond(status: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"statusCode": status, "headers": CORS_HEADERS, "body": json.dumps(payload, ensure_ascii=False)}


def _secret_ok(provided: Optional[str]) -> bool:
    if not QUERY_SECRET:
        return True  # no secret configured -> don't block (dev)
    return provided == QUERY_SECRET


def _check_secret(event: Dict[str, Any]) -> bool:
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    return _secret_ok(headers.get("x-query-secret"))


def prepare_query_context(output_format: str) -> Tuple[Optional[str], Dict[str, int]]:
    """Loads totals and builds the shared system prompt. Returns
    (system_prompt, totals); system_prompt is None when the DB is empty."""
    totals = load_totals()
    LOGGER.info("Totals: %s", json.dumps(totals))
    if totals.get("brands", 0) == 0:
        return None, totals
    system_prompt = build_system_prompt(
        load_schema_reference(), totals, build_query_examples(load_schema_columns()),
        output_format,
    )
    return system_prompt, totals


def compute_brands_referenced(
    answer: str, row_brand_names: Set[str], declared: Any = None
) -> List[str]:
    """Stored names the model saw in rows that made it into the answer,
    plus whatever it declared itself (buffered JSON path only)."""
    answer_lower = (answer or "").lower()
    referenced = {n for n in row_brand_names if n.lower() in answer_lower}
    if isinstance(declared, list):
        referenced.update(n for n in declared if isinstance(n, str) and n.strip())
    return sorted(referenced)


def _parse_request_body(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    body = event.get("body", event)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            return None
    return body if isinstance(body, dict) else None


def _extract_question(event: Dict[str, Any]) -> Optional[str]:
    body = _parse_request_body(event)
    if not body:
        return None
    q = body.get("question") or body.get("query") or body.get("q")
    return q.strip() if isinstance(q, str) and q.strip() else None


def _extract_provider(event: Dict[str, Any]) -> str:
    """One of "claude-opus" | "claude-sonnet" | "claude-haiku" | "gemini".
    "claude", anything unrecognized, or absent -> claude-sonnet, so existing
    clients keep today's exact behaviour."""
    body = _parse_request_body(event) or {}
    raw = body.get("provider")
    value = raw.strip().lower() if isinstance(raw, str) else ""
    if value == "gemini":
        return "gemini"
    if value in ("claude-opus", "opus"):
        return "claude-opus"
    if value in ("claude-haiku", "haiku"):
        return "claude-haiku"
    return "claude-sonnet"


def _extract_history(event: Dict[str, Any]) -> List[Dict[str, str]]:
    body = _parse_request_body(event)
    if not body:
        return []

    history = body.get("history")
    if not isinstance(history, list):
        return []

    valid_history: List[Dict[str, str]] = []
    for entry in history[-12:]:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        content = entry.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        valid_history.append({"role": role, "content": content[:2000]})

    return valid_history


def handler(event, context):
    # CORS preflight
    method = (event.get("requestContext", {}).get("http", {}) or {}).get("method")
    if method == "OPTIONS":
        return _respond(200, {"ok": True})

    if not _check_secret(event):
        LOGGER.warning("Rejected: bad or missing x-query-secret")
        return _respond(401, {"error": "unauthorized"})

    question = _extract_question(event)
    if not question:
        return _respond(400, {"error": "no question in payload; expected {\"question\": \"...\"}"})
    if len(question) > MAX_QUESTION_CHARS:
        return _respond(400, {"error": f"question too long (max {MAX_QUESTION_CHARS} chars)"})

    LOGGER.info("Question: %s", question)

    history = _extract_history(event)
    LOGGER.info("History entries: %s", len(history))

    provider = _extract_provider(event)
    LOGGER.info("Provider: %s", provider)

    try:
        system_prompt, _totals = prepare_query_context("json")
        if system_prompt is None:
            return _respond(200, {
                "answer": EMPTY_DB_ANSWER,
                "brands_referenced": [],
                "answered_from_data": False,
            })

        if provider == "gemini":
            try:
                final_text, any_rows, row_brand_names = run_gemini_agentic_query(
                    system_prompt, question, history
                )
            except GeminiUnavailableError as exc:
                return _respond(200, {
                    "answer": str(exc),
                    "brands_referenced": [],
                    "answered_from_data": False,
                })
        else:
            model_ids = model_ids_for(provider)
            LOGGER.info("Bedrock models for %s: %s", provider, model_ids)
            final_text, any_rows, row_brand_names = run_claude_agentic_query(
                get_bedrock_client(), system_prompt, question, history, model_ids
            )
        result = parse_answer(final_text)
        answer = str(result.get("answer", ""))
        LOGGER.info("Answer: %s", answer[:1000])

        return _respond(200, {
            "answer": answer,
            "brands_referenced": compute_brands_referenced(
                answer, row_brand_names, result.get("brands_referenced")
            ),
            "answered_from_data": any_rows,
        })
    except Exception as exc:
        LOGGER.exception("Query failed for question: %s", question)
        return _respond(500, {"error": str(exc)})


# --- streaming (SSE over Lambda Web Adapter) --------------------------------
def _sse_event(event: str, data: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def _stream_claude_message(bedrock_client, system_prompt, messages, model_ids, state):
    """One streaming Bedrock call. Yields ("token", text) for each text
    delta as it arrives, then exactly one ("message", (content, stop_reason))
    with the fully accumulated content blocks in Anthropic format.

    Model fallback: ValidationException-only fall-forward across model_ids,
    but ONLY while state["tokens_emitted"] is false — once answer text has
    reached the client, retrying on another model would interleave two
    answers, so we fail instead."""
    body = _request_body(system_prompt, messages)
    stream = None
    last_exc: Optional[Exception] = None
    for model_id in model_ids:
        try:
            response = bedrock_client.invoke_model_with_response_stream(
                modelId=model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            stream = response.get("body")
            last_exc = None
            break
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code != "ValidationException":
                LOGGER.exception("Bedrock streaming failed for model %s", model_id)
                raise RuntimeError(f"Bedrock query failed: {exc}") from exc
            if state["tokens_emitted"]:
                LOGGER.exception(
                    "Model %s unavailable but tokens already sent; not retrying", model_id
                )
                raise RuntimeError(f"Bedrock query failed: {exc}") from exc
            LOGGER.warning("Model %s unavailable in %s, trying next", model_id, AWS_REGION)
            last_exc = exc
        except Exception as exc:
            LOGGER.exception("Bedrock streaming failed for model %s", model_id)
            raise RuntimeError(f"Bedrock query failed: {exc}") from exc

    if stream is None:
        raise RuntimeError(
            f"No configured Bedrock model available in {AWS_REGION}: {model_ids}"
        ) from last_exc

    blocks: Dict[int, Dict[str, Any]] = {}
    stop_reason = None
    for event in stream:
        chunk = event.get("chunk")
        if not chunk:
            continue
        try:
            payload = json.loads(chunk["bytes"])
        except (KeyError, ValueError):
            continue
        ptype = payload.get("type")
        if ptype == "content_block_start":
            index = payload.get("index", 0)
            block = dict(payload.get("content_block") or {})
            if block.get("type") == "tool_use":
                block["_partial_json"] = ""
            blocks[index] = block
        elif ptype == "content_block_delta":
            index = payload.get("index", 0)
            block = blocks.setdefault(index, {"type": "text", "text": ""})
            delta = payload.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                block["text"] = block.get("text", "") + delta["text"]
                yield "token", delta["text"]
            elif delta.get("type") == "input_json_delta":
                block["_partial_json"] = (
                    block.get("_partial_json", "") + (delta.get("partial_json") or "")
                )
        elif ptype == "message_delta":
            stop_reason = (payload.get("delta") or {}).get("stop_reason") or stop_reason
        elif ptype == "message_stop":
            stop_reason = payload.get("stop_reason") or stop_reason

    content: List[Dict[str, Any]] = []
    for index in sorted(blocks):
        block = blocks[index]
        if block.get("type") == "tool_use":
            partial = block.pop("_partial_json", "")
            try:
                block["input"] = json.loads(partial) if partial else (block.get("input") or {})
            except json.JSONDecodeError:
                block["input"] = {}
        content.append(block)
    yield "message", (content, stop_reason)


def _stream_gemini_message(system_prompt, contents):
    """One streaming Gemini call (streamGenerateContent, alt=sse). Yields
    ("token", text) for each text part as it arrives, then exactly one
    ("message", parts) with the accumulated text/functionCall parts."""
    text_pieces: List[str] = []
    function_calls: List[Dict[str, Any]] = []
    response = _open_gemini_request(
        "streamGenerateContent", system_prompt, contents, "?alt=sse"
    )
    try:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if not data or data == "[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for part in _gemini_parts(chunk):
                if part.get("text"):
                    text_pieces.append(part["text"])
                    yield "token", part["text"]
                if "functionCall" in part:
                    function_calls.append(part["functionCall"])
    finally:
        response.close()

    parts: List[Dict[str, Any]] = []
    if text_pieces:
        parts.append({"text": "".join(text_pieces)})
    parts.extend({"functionCall": fc} for fc in function_calls)
    yield "message", parts


def _stream_claude_query(system_prompt, question, history, model_ids):
    """SSE byte generator for the Claude tiers. EVERY model call streams:
    text deltas are forwarded live as token events (optimistic — a message
    may open with preamble text and then turn out to be a tool round, in
    which case a reset event tells the client to clear the partial text
    before the loop continues). Tool blocks accumulate silently; when the
    message carries tool_use, run_sql executes with the same status events
    as before. Step exhaustion appends the forced-final message and streams
    that reply the same way (its tool calls are ignored)."""
    bedrock = get_bedrock_client()
    messages: List[Dict[str, Any]] = [
        {"role": entry["role"], "content": entry["content"]} for entry in history
    ]
    messages.append({"role": "user", "content": question})

    any_rows = False
    row_brand_names: Set[str] = set()
    state = {"tokens_emitted": False}

    for step in range(MAX_STEPS + 1):
        forced = step == MAX_STEPS
        if forced:
            messages.append({"role": "user", "content": FORCED_FINAL_MESSAGE_TEXT})

        text_emitted = False
        content: List[Dict[str, Any]] = []
        stop_reason = None
        for kind, payload in _stream_claude_message(
            bedrock, system_prompt, messages, model_ids, state
        ):
            if kind == "token":
                if not text_emitted:
                    yield _sse_event("status", {"message": "Writing the answer…"})
                    text_emitted = True
                state["tokens_emitted"] = True
                yield _sse_event("token", {"text": payload})
            else:
                content, stop_reason = payload

        # Block presence is authoritative; stop_reason is a cross-check only
        # (on Bedrock it arrives in message_delta, not always message_stop).
        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if forced or not tool_uses:
            answer = _final_text(content)
            yield _sse_event("done", {
                "brands_referenced": compute_brands_referenced(answer, row_brand_names),
                "answered_from_data": any_rows,
            })
            return

        if text_emitted:
            # Optimistic preamble preceded a tool call — client must clear it.
            yield _sse_event("reset", {})

        messages.append({"role": "assistant", "content": content})
        tool_results = []
        for tool_use in tool_uses:
            yield _sse_event("status", {"message": "Querying the database…"})
            sql = (tool_use.get("input") or {}).get("sql", "")
            LOGGER.info("run_sql step %s: %s", step, sql[:500])
            output = run_readonly_sql(sql)
            rows = _rows_from_tool_output(output)
            if rows:
                any_rows = True
                row_brand_names.update(_brand_names_from_rows(rows))
            elif not output.startswith("["):
                LOGGER.info("run_sql step %s returned error: %s", step, output[:300])
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use.get("id"),
                    "content": output,
                }
            )
        yield _sse_event("status", {"message": "Looking at the results…"})
        messages.append({"role": "user", "content": tool_results})


def _stream_gemini_query(system_prompt, question, history):
    """SSE byte generator for Gemini, same shape as _stream_claude_query:
    every call streams, preamble text before a functionCall is reset, and
    step exhaustion streams the forced-final reply."""
    contents: List[Dict[str, Any]] = [
        {
            "role": "user" if entry["role"] == "user" else "model",
            "parts": [{"text": entry["content"]}],
        }
        for entry in history
    ]
    contents.append({"role": "user", "parts": [{"text": question}]})

    any_rows = False
    row_brand_names: Set[str] = set()

    for step in range(MAX_STEPS + 1):
        forced = step == MAX_STEPS
        if forced:
            contents.append({"role": "user", "parts": [{"text": FORCED_FINAL_MESSAGE_TEXT}]})

        text_emitted = False
        parts: List[Dict[str, Any]] = []
        for kind, payload in _stream_gemini_message(system_prompt, contents):
            if kind == "token":
                if not text_emitted:
                    yield _sse_event("status", {"message": "Writing the answer…"})
                    text_emitted = True
                yield _sse_event("token", {"text": payload})
            else:
                parts = payload

        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if forced or not calls:
            answer = "".join(p.get("text", "") for p in parts).strip()
            yield _sse_event("done", {
                "brands_referenced": compute_brands_referenced(answer, row_brand_names),
                "answered_from_data": any_rows,
            })
            return

        if text_emitted:
            # Optimistic preamble preceded a functionCall — client clears it.
            yield _sse_event("reset", {})

        contents.append({"role": "model", "parts": parts})
        response_parts = []
        for call in calls:
            yield _sse_event("status", {"message": "Querying the database…"})
            sql = (call.get("args") or {}).get("sql", "")
            LOGGER.info("run_sql step %s: %s", step, sql[:500])
            output = run_readonly_sql(sql)
            rows = _rows_from_tool_output(output)
            if rows:
                any_rows = True
                row_brand_names.update(_brand_names_from_rows(rows))
            elif not output.startswith("["):
                LOGGER.info("run_sql step %s returned error: %s", step, output[:300])
            response_parts.append(
                {
                    "functionResponse": {
                        "name": call.get("name", RUN_SQL_TOOL["name"]),
                        "response": {"result": output},
                    }
                }
            )
        yield _sse_event("status", {"message": "Looking at the results…"})
        contents.append({"role": "user", "parts": response_parts})


def stream_query_events(question: str, history: List[Dict[str, str]], provider: str):
    """Top-level SSE generator for POST /query-stream. Never raises: every
    failure becomes an error event with a user-safe message."""
    try:
        system_prompt, _totals = prepare_query_context("text")
        if system_prompt is None:
            yield _sse_event("token", {"text": EMPTY_DB_ANSWER})
            yield _sse_event("done", {"brands_referenced": [], "answered_from_data": False})
            return
        if provider == "gemini":
            yield from _stream_gemini_query(system_prompt, question, history)
        else:
            model_ids = model_ids_for(provider)
            LOGGER.info("Bedrock models for %s: %s", provider, model_ids)
            yield from _stream_claude_query(system_prompt, question, history, model_ids)
    except GeminiUnavailableError as exc:
        yield _sse_event("error", {"message": str(exc)})
    except Exception:
        LOGGER.exception("Streaming query failed for question: %s", question)
        yield _sse_event("error", {"message": "The query failed — please try again in a moment."})


# --- streaming ASGI app (Lambda Web Adapter, POST /query-stream) ------------
# Served by uvicorn behind the Lambda Web Adapter layer on a SEPARATE Lambda
# function (Function URL with RESPONSE_STREAM). The API Gateway function
# keeps handler() above and must work without Starlette, so the import is
# guarded.
try:
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route

    _HAS_STARLETTE = True
except ImportError:
    _HAS_STARLETTE = False

SSE_HEADERS = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache",
    # SSE must not be buffered or compressed anywhere on the path.
    "X-Accel-Buffering": "no",
}


def _ensure_stream_logging() -> None:
    """Restores kore_query logging under uvicorn. Uvicorn's startup logging
    config gives its own loggers handlers but leaves the root logger bare,
    so this module's INFO records (run_sql statements, provider, raw API
    errors) vanish on the streaming function. Approach: attach a stdout
    StreamHandler directly to LOGGER at ASGI startup — chosen over a custom
    uvicorn log_config because it keeps the fix in this module and, since it
    runs only when the ASGI app starts, cannot touch the buffered Lambda
    path (which shares this bundle and where the runtime's root handler
    already works). Idempotent: a marker attribute prevents a duplicate
    handler if the module is imported or started twice."""
    if any(getattr(h, "_kore_query_stream", False) for h in LOGGER.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    handler._kore_query_stream = True
    LOGGER.addHandler(handler)
    # Our handler is now the single emitter; don't also bubble to root in
    # case a future uvicorn log_config adds a root handler (double lines).
    LOGGER.propagate = False


if _HAS_STARLETTE:

    @contextlib.asynccontextmanager
    async def _lifespan(app):
        _ensure_stream_logging()
        yield

    async def _health(request):
        # Lambda Web Adapter readiness check (AWS_LWA_READINESS_CHECK_PATH=/).
        return Response("ok")

    async def _query_stream_options(request):
        return Response(status_code=200, headers=dict(_CORS_ALLOW))

    async def _query_stream(request):
        if not _secret_ok(request.headers.get("x-query-secret")):
            LOGGER.warning("Rejected: bad or missing x-query-secret")
            return JSONResponse(
                {"error": "unauthorized"}, status_code=401, headers=dict(_CORS_ALLOW)
            )
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            body = {}
        # The _extract_* helpers accept a plain body dict as their "event".
        question = _extract_question(body)
        if not question:
            return JSONResponse(
                {"error": "no question in payload; expected {\"question\": \"...\"}"},
                status_code=400, headers=dict(_CORS_ALLOW),
            )
        if len(question) > MAX_QUESTION_CHARS:
            return JSONResponse(
                {"error": f"question too long (max {MAX_QUESTION_CHARS} chars)"},
                status_code=400, headers=dict(_CORS_ALLOW),
            )
        provider = _extract_provider(body)
        history = _extract_history(body)
        LOGGER.info("Streaming question (provider %s, history %s): %s",
                    provider, len(history), question)
        return StreamingResponse(
            stream_query_events(question, history, provider),
            headers={**SSE_HEADERS, **_CORS_ALLOW},
        )

    asgi_app = Starlette(routes=[
        Route("/", _health, methods=["GET"]),
        Route("/query-stream", _query_stream, methods=["POST"]),
        Route("/query-stream", _query_stream_options, methods=["OPTIONS"]),
    ], lifespan=_lifespan)
else:
    asgi_app = None
