# Assignment 3 — NumPy: Player–Season Metrics

Course: INFO-B 211 (Information Infrastructure II)  
Dataset: `Players_stats_by_season_full_details.csv` (Kaggle subset)

## What this project does (in simple words)
I load a basketball stats file and compute these metrics for **each player + season**:

- **FG%** = FGM / FGA  
- **3P%** = 3PM / 3PA  
- **FT%** = FTM / FTA  
- **Overall%** = (FGM + 3PM + FTM) / (FGA + 3PA + FTA)  
- **PPG** = Points / Games  
- **PPM** = Points / Minutes (if Minutes look per-game, multiply by Games)  
- **BLK/G** = Blocks / Games  
- **STL/G** = Steals / Games

Then I sort each metric and save **Top-100** lists to CSV.

---

## How to run

### Option 1 — Script (reproducible)
```bash
python3 analysis.py --data "Players_stats_by_season_full_details.csv" --out_dir outputs --save_wide
