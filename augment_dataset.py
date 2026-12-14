"""
Augment data.csv với 3 nguồn:
1. customer_success_negative_agent_messages_10k.csv — Score 1-2 (cộc lốc, đẩy việc)
2. customer_success_positive_agent_messages_score_4_5_10k.csv — Score 4-5 (xin lỗi, giải pháp)
3. seed_bad_samples module — Score 1-2 (chửi tục THẬT mà các dataset trên đã censor)

Skip ViHSD (social media, domain shift) — dataset CS quality hơn nhiều.

Cleaning:
- Remove "Mã case #..." metadata (21% samples có pattern này, model có thể overfit)
- Strip whitespace
"""
import re
from pathlib import Path

import pandas as pd

from seed_bad_samples import build_seed_samples

DATA_DIR = Path(__file__).resolve().parent / 'data'
ORIGINAL_CSV = DATA_DIR / 'data.csv'
CS_NEG_CSV = DATA_DIR / 'customer_success_negative_agent_messages_10k.csv'
CS_POS_CSV = DATA_DIR / 'customer_success_positive_agent_messages_score_4_5_10k.csv'
OUTPUT_CSV = DATA_DIR / 'data_augmented.csv'

RANDOM_STATE = 42

# Patterns cần clean — metadata không relevant với quality scoring
CLEAN_PATTERNS = [
    r'\s*Mã case #\d+\.?\s*$',         # "Mã case #9663." cuối câu
    r'\s*Mã case #\d+\.?\s*',           # giữa câu (rare)
    r'\s*Case ID:?\s*#?\d+\.?\s*$',     # variant
    r'\s*Ticket #?\d+\.?\s*$',          # variant
]


def clean_message(text: str) -> str:
    if pd.isna(text):
        return ''
    s = str(text)
    for pat in CLEAN_PATTERNS:
        s = re.sub(pat, '', s, flags=re.IGNORECASE)
    return s.strip()


def load_and_clean_cs_dataset(path: Path, dataset_name: str) -> pd.DataFrame:
    """Load CS dataset, clean message, rename columns."""
    df = pd.read_csv(path)
    # Filter only agent messages (mọi sample đều là agent nhưng safety check)
    if 'is_agent_message' in df.columns:
        df = df[df['is_agent_message'] == True]

    # Clean message
    df['message_clean'] = df['message'].apply(clean_message)
    df = df[df['message_clean'].str.len() >= 10]  # bỏ message quá ngắn sau clean

    out = pd.DataFrame({
        'tin_nhan': df['message_clean'],
        'diem': df['score'].astype(int),
    })
    print(f"  {dataset_name}: {len(out)} samples (cleaned)")
    print(f"    Score distribution: {out['diem'].value_counts().sort_index().to_dict()}")
    return out


def main():
    print("="*80)
    print("Loading datasets...")
    print("="*80)

    # 1. Original
    original = pd.read_csv(ORIGINAL_CSV)
    print(f"\nOriginal data.csv: {len(original)} samples")
    print(f"  Score distribution: {original['diem'].value_counts().sort_index().to_dict()}")

    # 2. Customer Success Negative (Score 1-2)
    print(f"\nLoading CS Negative...")
    cs_neg = load_and_clean_cs_dataset(CS_NEG_CSV, 'CS Negative')

    # 3. Customer Success Positive (Score 4-5)
    print(f"\nLoading CS Positive...")
    cs_pos = load_and_clean_cs_dataset(CS_POS_CSV, 'CS Positive')

    # 4. Seed bad samples (chửi tục THẬT)
    print(f"\nLoading seed bad samples (chửi tục thật)...")
    seed = build_seed_samples()
    seed_df = pd.DataFrame(seed)
    seed_df.columns = ['tin_nhan', 'diem']
    print(f"  Seed: {len(seed_df)} samples")
    print(f"    Score distribution: {seed_df['diem'].value_counts().sort_index().to_dict()}")

    # Combine all
    print("\n" + "="*80)
    print("Combining...")
    print("="*80)
    combined = pd.concat([original, cs_neg, cs_pos, seed_df], ignore_index=True)

    # Final clean: bỏ duplicate dựa trên tin_nhan
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=['tin_nhan'], keep='first')
    print(f"\nDeduplicated: {before_dedup} -> {len(combined)} (-{before_dedup - len(combined)})")

    # Shuffle
    combined = combined.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"\nFINAL dataset: {len(combined)} samples")
    print(f"  Score distribution: {combined['diem'].value_counts().sort_index().to_dict()}")
    counts = combined['diem'].value_counts().sort_index()
    total = counts.sum()
    print(f"  % distribution:")
    for score, cnt in counts.items():
        print(f"    Score {score}: {cnt:>6} ({cnt/total*100:.1f}%)")

    combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Saved: {OUTPUT_CSV}")

    # Preview cleaned samples
    print("\n" + "="*80)
    print("Preview samples per score:")
    print("="*80)
    for score in [1, 2, 3, 4, 5]:
        print(f"\n[Score {score}]")
        for txt in combined[combined['diem'] == score]['tin_nhan'].sample(2, random_state=RANDOM_STATE).values:
            print(f"  - {txt[:130]}")


if __name__ == '__main__':
    main()
