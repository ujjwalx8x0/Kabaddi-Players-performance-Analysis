import pandas as pd

NUMERIC = ["minutes_played","raid_attempts","successful_raids","touch_points","bonus_points",
           "tackle_attempts","successful_tackles","tackle_points","super_raids","super_tackles"]

def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    required = ["match_id","match_date","team","opponent","player_id","player_name","role"] + NUMERIC
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if (df[c] < 0).any():
            raise ValueError(f"Negative values found in {c}. Please correct the source data.")
    if (df.successful_raids > df.raid_attempts).any():
        raise ValueError("successful_raids cannot exceed raid_attempts.")
    if (df.successful_tackles > df.tackle_attempts).any():
        raise ValueError("successful_tackles cannot exceed tackle_attempts.")
    df["match_date"] = pd.to_datetime(df.match_date, errors="coerce")
    df["total_points"] = df.touch_points + df.bonus_points + df.tackle_points
    df["raid_success_pct"] = (df.successful_raids / df.raid_attempts.replace(0, pd.NA) * 100).fillna(0).round(1)
    df["tackle_success_pct"] = (df.successful_tackles / df.tackle_attempts.replace(0, pd.NA) * 100).fillna(0).round(1)
    return df

def leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["player_id","player_name","team","role"], dropna=False).agg(
        matches=("match_id","nunique"), total_points=("total_points","sum"),
        raid_attempts=("raid_attempts","sum"), successful_raids=("successful_raids","sum"),
        tackle_attempts=("tackle_attempts","sum"), successful_tackles=("successful_tackles","sum")
    ).reset_index()
    out["raid_success_pct"] = (out.successful_raids / out.raid_attempts.replace(0,pd.NA)*100).fillna(0).round(1)
    out["tackle_success_pct"] = (out.successful_tackles / out.tackle_attempts.replace(0,pd.NA)*100).fillna(0).round(1)
    out["points_per_match"] = (out.total_points / out.matches.replace(0,pd.NA)).fillna(0).round(2)
    out = out.sort_values(["total_points","points_per_match"], ascending=False).reset_index(drop=True)
    out.insert(0,"rank",range(1,len(out)+1))
    return out

def player_summary(rows: pd.DataFrame) -> dict:
    matches = max(rows.match_id.nunique(),1)
    ra = rows.raid_attempts.sum()
    ta = rows.tackle_attempts.sum()
    pts = rows.total_points.sum()
    return {
        "total_points": pts,
        "points_per_match": pts/matches,
        "raid_success_pct": round(rows.successful_raids.sum()/ra*100,1) if ra else 0,
        "tackle_success_pct": round(rows.successful_tackles.sum()/ta*100,1) if ta else 0
    }
