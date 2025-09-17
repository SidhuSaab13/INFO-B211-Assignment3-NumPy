#!/usr/bin/env python3
# Assignment 3 — NumPy-only
import os, csv, math, argparse
from typing import List, Optional, Tuple, Dict
import numpy as np

def read_table(path: str) -> Tuple[List[str], list]:
    """Read CSV or TSV -> (header, rows[str])."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    delim = "\t" if path.lower().endswith(".tsv") else ","
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter=delim)
        rows = list(r)
    if not rows:
        raise ValueError("Empty file")
    return rows[0], rows[1:]

def col_index(header: List[str], variants: List[str]) -> Optional[int]:
    low = [h.strip().lower() for h in header]
    for v in variants:
        if v.strip().lower() in low:
            return low.index(v.strip().lower())
    return None

def fnum(x: str) -> float:
    try: return float(x)
    except: return float("nan")

class StatsAnalyzer:
    """Small class to keep code tidy and match the 'class design' ask."""
    C = {
        "player": ["Player","player","Name"],
        "season": ["Season","season","Year","Year_Season"],
        "fgm": ["FGM","FG","FieldGoalsMade","FG_Made"],
        "fga": ["FGA","FGAtt","FieldGoalsAttempted","FG_Att"],
        "x3pm": ["3PM","3P","ThreePM","3P_Made","3FGM"],
        "x3pa": ["3PA","ThreePA","3P_Att","3FGA"],
        "ftm": ["FTM","FT","FreeThrowsMade","FT_Made"],
        "fta": ["FTA","FT_Att","FreeThrowsAttempted"],
        "pts": ["PTS","Points","TotalPoints"],
        "g":   ["G","GP","Games"],
        "mp":  ["MP","Minutes","MIN","MinutesPlayed","MP_Total","MP_per_game"],
        "blk": ["BLK","Blocks"],
        "stl": ["STL","Steals"],
    }

    def __init__(self, header: List[str], rows: list):
        self.header = header
        self.data = np.array(rows, dtype=object)
        self.idx = {k: col_index(header, v) for k, v in self.C.items()}
        need = ["player","season","fgm","fga","x3pm","x3pa","ftm","fta","pts"]
        missing = [k for k in need if self.idx.get(k) is None]
        if missing:
            raise ValueError(f"Missing columns: {missing}\nHeader seen: {header}")

    def _f(self, key: str) -> np.ndarray:
        c = self.idx.get(key)
        if c is None:
            return np.full((self.data.shape[0],), float("nan"))
        return np.vectorize(fnum)(self.data[:, c])

    def _s(self, key: str) -> np.ndarray:
        c = self.idx.get(key)
        if c is None:
            return np.array([""], dtype=object).repeat(self.data.shape[0])
        return self.data[:, c].astype(object)

    def compute_metrics(self) -> Dict[str, np.ndarray]:
        fgm, fga = self._f("fgm"), self._f("fga")
        tpm, tpa = self._f("x3pm"), self._f("x3pa")
        ftm, fta = self._f("ftm"), self._f("fta")
        pts, g, mp = self._f("pts"), self._f("g"), self._f("mp")
        blk, stl = self._f("blk"), self._f("stl")

        def acc(made, att):
            den = att.copy(); den[den == 0] = np.nan
            return made / den

        fg_acc = acc(fgm, fga)
        tp_acc = acc(tpm, tpa)
        ft_acc = acc(ftm, fta)

        overall_made = fgm + tpm + ftm
        overall_att  = fga + tpa + fta
        overall_att[overall_att == 0] = np.nan
        overall_acc = overall_made / overall_att

        g_safe = g.copy(); g_safe[g_safe == 0] = np.nan
        ppg = pts / g_safe

        mp_total = mp.copy()
        with np.errstate(invalid='ignore'):
            if np.nanmean(mp) is not None and np.nanmean(mp) < 48 and not np.all(np.isnan(g)):
                mp_total = mp * g
        mp_total[mp_total == 0] = np.nan
        ppm = pts / mp_total

        blk_pg = blk / g_safe if not np.all(np.isnan(blk)) else np.full_like(ppg, np.nan)
        stl_pg = stl / g_safe if not np.all(np.isnan(stl)) else np.full_like(ppg, np.nan)

        return {
            "player": self._s("player"),
            "season": self._s("season"),
            "fg_acc": fg_acc, "tp_acc": tp_acc, "ft_acc": ft_acc,
            "overall_acc": overall_acc, "ppg": ppg, "ppm": ppm,
            "blk_pg": blk_pg, "stl_pg": stl_pg
        }

    def top100(self, values: np.ndarray, players: np.ndarray, seasons: np.ndarray):
        v = values.astype(float)
        mask = ~np.isnan(v)
        idxs = np.where(mask)[0]
        order = idxs[np.argsort(v[idxs])[::-1]][:100]
        return [(str(players[i]), str(seasons[i]), float(v[i])) for i in order]

    def write_top100_csv(self, name: str, rows: list, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"top100_{name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["rank","player","season",name])
            for r,(p,s,val) in enumerate(rows, 1):
                w.writerow([r,p,s,f"{val:.6f}"])
        print("Wrote:", path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="players_stats_by_season_full_details.csv",
                    help="CSV or TSV input")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--save_wide", action="store_true")
    args = ap.parse_args()

    header, rows = read_table(args.data)
    an = StatsAnalyzer(header, rows)
    M = an.compute_metrics()

    metrics = [
        ("fg_acc","field_goal_accuracy"),
        ("tp_acc","three_point_accuracy"),
        ("ft_acc","free_throw_accuracy"),
        ("ppg","average_points_per_game"),
        ("overall_acc","overall_shooting_accuracy"),
        ("blk_pg","average_blocks_per_game"),
        ("stl_pg","average_steals_per_game"),
        ("ppm","average_points_per_minute"),
    ]
    for k, nice in metrics:
        top = an.top100(M[k], M["player"], M["season"])
        an.write_top100_csv(nice, top, args.out_dir)

    if args.save_wide:
        path = os.path.join(args.out_dir, "all_metrics_by_row.csv")
        cols = ["player","season","fg_acc","tp_acc","ft_acc","overall_acc","ppg","ppm","blk_pg","stl_pg"]
        with open(path,"w",newline="",encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(cols)
            for i in range(len(M["player"])):
                def fmt(x):
                    try:
                        v = float(x)
                        return "" if math.isnan(v) else f"{v:.6f}"
                    except: return ""
                w.writerow([M["player"][i], M["season"][i], *[fmt(M[c][i]) for c in cols[2:]]])
        print("Wrote:", path)

if __name__ == "__main__":
    main()
