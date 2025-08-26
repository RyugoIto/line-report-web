import os, re, json
from collections import Counter
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY が未設定です。.env か環境変数で設定してください。")
client = OpenAI(api_key=API_KEY)

TIME_LINE_RE = re.compile(r"^\s*\d{1,2}:\d{2}\s+(.+?)\s(.*)$", re.MULTILINE)

def to_iso_date(s: str) -> str:
    s = s.strip().replace("/", "-").replace(".", "-")
    try:
        return datetime.strptime(s.split()[0], "%Y-%m-%d").strftime("%Y-%m-%d")
    except Exception:
        return ""

def parse_dates_and_names(chat: str):
    dates = []
    for m in re.finditer(r"^\s*(\d{4}[./-]\d{2}[./-]\d{2})\b", chat, flags=re.MULTILINE):
        iso = to_iso_date(m.group(1))
        if iso: dates.append(iso)
    from_date = min(dates) if dates else ""
    to_date   = max(dates) if dates else ""

    name_counts = Counter()
    for m in TIME_LINE_RE.finditer(chat):
        raw_name = m.group(1).strip()
        name = raw_name.split("(")[0].strip()
        if name: name_counts[name] += 1
    top2 = [n for n,_ in name_counts.most_common(2)]
    return from_date, to_date, top2

def filter_by_period(chat: str, date_from: str|None, date_to: str|None) -> str:
    if not date_from and not date_to:
        return chat
    lines = chat.splitlines()
    out, keep = [], False
    for ln in lines:
        m = re.match(r"^\s*(\d{4}[./-]\d{2}[./-]\d{2})\b", ln)
        if m:
            current = to_iso_date(m.group(1))
            keep = True
            if date_from and current and current < date_from: keep = False
            if date_to   and current and current > date_to:   keep = False
        if keep: out.append(ln)
    return "\n".join(out) if out else chat

def count_messages(chat: str) -> int:
    return len(TIME_LINE_RE.findall(chat))

JSON_TEMPLATE = """あなたはLINEトーク履歴（日本語）から会話分析を行うアナリストです。対象は特定の関係段階に限定しません。実際のトークから読み取れる関係に自然に適合する中立表現で出力してください。
【補助規則】
- 括弧付き表示名（例: いとうめい(メモ)）は **括弧前** を名前として扱う。
- 数値は 0〜100 の整数（合計100±1は許容）。出力はJSONのみ。

【入力メタ】
- 期間（プリプロセス推定）: {from_date} 〜 {to_date}
- 参加者名候補: {name_candidates}
- 自分の名前ヒント: {self_name_hint}

【スキーマ】
{
  "names": {
    "self": "<自分LINE名 or 不明>",
    "partner": "<相手LINE名 or 不明>"
  },
  "period": { "from": "<YYYY-MM-DD or 不明>", "to": "<YYYY-MM-DD or 不明>" },

  "sentiment": {
    "self":    {"positive": 0-100, "negative": 0-100, "neutral": 0-100},
    "partner": {"positive": 0-100, "negative": 0-100, "neutral": 0-100}
  },

  "mbti_axes": {
    "self":    {"E":0-100,"I":0-100,"S":0-100,"N":0-100,"T":0-100,"F":0-100,"J":0-100,"P":0-100,"leadership":0-100},
    "partner": {"E":0-100,"I":0-100,"S":0-100,"N":0-100,"T":0-100,"F":0-100,"J":0-100,"P":0-100,"leadership":0-100}
  },

  "deep_psychology": {
    "<self_name>_view_of_<partner_name>": "<{self_name_hint} が <partner_name> をどう見ているか（3〜5文）> [推測]",
    "<partner_name>_view_of_<self_name>": "<<partner_name> が {self_name_hint} をどう見ているか（3〜5文）> [推測]",
    "background": "<価値観/スタイル差と影響（2〜4文）> [推測]",
    "traits": {
      "self":    {"self_awareness":{"score":0-100,"note":"<所見>"}, "trust":{"score":0-100,"note":"<所見>"}, "emotional_stability":{"score":0-100,"note":"<所見>"}, "cooperativeness":{"score":0-100,"note":"<所見>"}, "future_orientation":{"score":0-100,"note":"<所見>"} },
      "partner": {"self_awareness":{"score":0-100,"note":"<所見>"}, "trust":{"score":0-100,"note":"<所見>"}, "emotional_stability":{"score":0-100,"note":"<所見>"}, "cooperativeness":{"score":0-100,"note":"<所見>"}, "future_orientation":{"score":0-100,"note":"<所見>"} }
    }
  },

  "keywords_top10": [ {"word":"<語>","occurrences":<発言ヒット数>}, ... up to 10 ],

  "relationship_score": 0-100,
  "summary": { "overall": "<1〜2文の汎用総評（恋愛前提語は避ける）>" }
}

【重要】
- deep_psychology のキー <self_name>/<partner_name> には実際のLINE名を埋め込み、文章中でも名前で言及すること。
- keywords_top10 の occurrences は「その語が含まれる発言数」です（文字列一致で良い）。

【会話テキスト（そのまま解析）】
"""

def build_prompt(chat_text: str, from_date: str, to_date: str, name_candidates: list[str], self_name_hint: str|None):
    meta = {
        "from_date": from_date or "<不明>",
        "to_date": to_date or "<不明>",
        "name_candidates": ", ".join(name_candidates) if name_candidates else "<検出できず>",
        "self_name_hint": self_name_hint or "<未指定>",
    }
    tmpl = JSON_TEMPLATE
    for k, v in meta.items():
        tmpl = tmpl.replace("{"+k+"}", v)
    return tmpl + chat_text

def call_llm_json(prompt: str, model="gpt-4o-mini", temperature=0.4) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content": prompt}],
        temperature=temperature,
        response_format={"type":"json_object"},
    )
    txt = resp.choices[0].message.content
    return json.loads(txt)

def analyze(chat_text: str, date_from: str|None, date_to: str|None, self_name: str|None, model="gpt-4o-mini", temperature=0.4):
    filtered = filter_by_period(chat_text, date_from, date_to)
    fr, to, names = parse_dates_and_names(filtered)
    total_msgs = count_messages(filtered)
    prompt = build_prompt(filtered, fr, to, names, self_name)
    data = call_llm_json(prompt, model=model, temperature=temperature)
    return data, total_msgs

def render_d3_html_string(data: dict, total_msgs: int) -> str:
    payload = {
        "names": data.get("names", {}),
        "period": data.get("period", {}),
        "sentiment": data.get("sentiment", {}),
        "mbti_axes": data.get("mbti_axes", {}),
        "relationship_score": data.get("relationship_score", None),
        "summary": data.get("summary", {}),
        "keywords_top10": data.get("keywords_top10", []),
        "total_msgs": int(total_msgs),
    }
    js_data = json.dumps(payload, ensure_ascii=False)
    return js_data
