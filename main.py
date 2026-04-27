from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import json
import os
import uuid
from datetime import datetime
import httpx

app = FastAPI(title="MR-7 Trading Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "YOUR_API_KEY")
DATA_FILE = "trades.json"

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_data():
    if not os.path.exists(DATA_FILE):
        return {"signals": [], "logged_trades": []}
    with open(DATA_FILE) as f:
        return json.load(f)

def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

# ── Models ───────────────────────────────────────────────────────────────────

class TradeLog(BaseModel):
    signal_id: str
    took_trade: bool
    outcome: Optional[str] = None   # "WIN" | "LOSS" | "PENDING"
    actual_move_pct: Optional[float] = None
    notes: Optional[str] = None

class ScanRequest(BaseModel):
    tickers: List[str]

# ── Feature Engine ────────────────────────────────────────────────────────────

def build_mock_features(ticker: str) -> dict:
    """
    In production replace this with real API calls to
    Alpha Vantage / Polygon.io / IEX Cloud.
    For now returns mock data so the pipeline runs end-to-end.
    """
    import random
    random.seed(hash(ticker) % 9999)
    return {
        "ticker": ticker,
        "price": round(random.uniform(10, 200), 2),
        "price_change_1d": round(random.uniform(-10, 10), 2),
        "volume_ratio": round(random.uniform(0.5, 3.5), 2),
        "rsi": round(random.uniform(15, 85), 1),
        "ma20_distance": round(random.uniform(-12, 12), 2),
        "news_headlines": [
            f"{ticker} sees unusual volume spike",
            f"Analysts revise {ticker} price target"
        ]
    }

# ── Risk Engine ────────────────────────────────────────────────────────────────

def risk_filter(signal: dict) -> str:
    if signal.get("confidence", 0) < 70:
        return "REJECT"
    move = signal.get("expected_move_pct", 0)
    if abs(move) < 0.5:
        return "REJECT"
    if signal.get("event_risk", False):
        return "REJECT"
    return "APPROVE"

# ── Claude Signal Engine ───────────────────────────────────────────────────────

async def run_claude_signal(features: dict) -> Optional[dict]:
    prompt = f"""You are a systematic short-term trading signal engine focused on mean reversion.

Analyze this market data and classify if a mean-reversion opportunity exists:

{json.dumps(features, indent=2)}

ONLY output a trade if ALL conditions are met:
- Overreaction present (price move ±3% or more)
- RSI < 30 OR RSI > 70
- Volume spike > 1.5x average
- No obvious binary event risk

If a valid trade exists, respond with ONLY this JSON (no other text):
{{
  "ticker": "...",
  "direction": "LONG" or "SHORT",
  "confidence": <integer 0-100>,
  "reason": "<max 2 lines>",
  "entry_price": <number>,
  "stop_loss": <number>,
  "take_profit": <number>,
  "expected_move_pct": <number>,
  "time_horizon": "3-7 days",
  "event_risk": false
}}

If NO valid trade exists, respond with exactly: NO_TRADE"""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json"
            },
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 500,
                "messages": [{"role": "user", "content": prompt}]
            }
        )
    
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Claude API error: {resp.text}")
    
    text = resp.json()["content"][0]["text"].strip()
    
    if text == "NO_TRADE":
        return None
    
    # Strip markdown fences if present
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "MR-7 Trading Assistant running"}

@app.post("/scan")
async def scan_tickers(req: ScanRequest):
    """Run the full pipeline on a list of tickers."""
    results = []
    
    for ticker in req.tickers[:10]:  # cap at 10
        features = build_mock_features(ticker)
        
        try:
            signal = await run_claude_signal(features)
        except Exception as e:
            continue
        
        if signal is None:
            continue
        
        verdict = risk_filter(signal)
        if verdict != "APPROVE":
            continue
        
        trade = {
            "id": str(uuid.uuid4()),
            "ticker": signal["ticker"],
            "direction": signal["direction"],
            "confidence": signal["confidence"],
            "reason": signal["reason"],
            "entry_price": signal["entry_price"],
            "stop_loss": signal["stop_loss"],
            "take_profit": signal["take_profit"],
            "expected_move_pct": signal["expected_move_pct"],
            "time_horizon": signal["time_horizon"],
            "status": "WAITING_EXECUTION",
            "created_at": datetime.utcnow().isoformat()
        }
        
        data = load_data()
        data["signals"].append(trade)
        save_data(data)
        results.append(trade)
    
    return {"signals": results, "scanned": len(req.tickers)}

@app.get("/signals")
def get_signals():
    """Get all approved signals."""
    data = load_data()
    return {"signals": data["signals"]}

@app.post("/log")
def log_trade(entry: TradeLog):
    """Log whether you took a trade and the outcome."""
    data = load_data()
    
    log = {
        "id": str(uuid.uuid4()),
        "signal_id": entry.signal_id,
        "took_trade": entry.took_trade,
        "outcome": entry.outcome,
        "actual_move_pct": entry.actual_move_pct,
        "notes": entry.notes,
        "logged_at": datetime.utcnow().isoformat()
    }
    
    data["logged_trades"].append(log)
    save_data(data)
    return {"success": True, "log": log}

@app.get("/stats")
def get_stats():
    """Return win/loss stats and learning insights."""
    data = load_data()
    logs = [l for l in data["logged_trades"] if l["took_trade"]]
    
    total = len(logs)
    wins = len([l for l in logs if l.get("outcome") == "WIN"])
    losses = len([l for l in logs if l.get("outcome") == "LOSS"])
    pending = len([l for l in logs if l.get("outcome") == "PENDING"])
    
    win_rate = round((wins / (wins + losses)) * 100, 1) if (wins + losses) > 0 else 0
    
    return {
        "total_trades_taken": total,
        "wins": wins,
        "losses": losses,
        "pending": pending,
        "win_rate_pct": win_rate
    }
