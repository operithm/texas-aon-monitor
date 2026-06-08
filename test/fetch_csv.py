import requests
import pandas as pd

def parse_winning_csv(text: str):
    lines = text.strip().split('\n')
    records = []
    for line in lines:
        parts = line.split(',')
        if len(parts) < 16:
            continue
        try:
            month = int(parts[1])
            day = int(parts[2])
            year = int(parts[3])
            draw_date = f"{year}-{month:02d}-{day:02d}"
            numbers = [int(x) for x in parts[4:16]]
            # Get machine/ball set if available (last columns)
            machine = parts[-2] if len(parts) >= 18 else "Unknown"
            ball_set = parts[-1] if len(parts) >= 18 else "0"
            records.append({
                'Draw Date': draw_date,
                'Winning Numbers': ' '.join(map(str, numbers)),
                'Drawing Machine': machine,
                'Ball Set': ball_set
            })
        except (ValueError, IndexError):
            continue
    return pd.DataFrame(records)

def parse_pretest_csv(text: str):
    lines = text.strip().split('\n')
    records = []
    for line in lines:
        parts = line.split(',')
        if len(parts) < 18:
            continue
        try:
            month = int(parts[1])
            day = int(parts[2])
            year = int(parts[3])
            draw_date = f"{year}-{month:02d}-{day:02d}"
            pre_test_num = int(parts[4])
            numbers = [int(x) for x in parts[5:17]]
            records.append({
                'Draw Date': draw_date,
                'Pre-Test #': pre_test_num,
                'Pre-Test Numbers': ' '.join(map(str, numbers)),
                'Drawing Machine': parts[-2],
                'Ball Set': parts[-1]
            })
        except (ValueError, IndexError):
            continue
    return pd.DataFrame(records)

url = "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingmorning.csv"
r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
df = parse_winning_csv(r.text)
print(df.head())


