"""Prepare the pinned historical research data without training or overwriting files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import pandas as pd
from src.data_loader import RAW_FILES, DATASET, prepare_research_data, load_raw_partition
from src.features import build_research_features, FEATURE_COLUMNS, METADATA_COLUMNS, TARGET

ROOT = Path(__file__).resolve().parent
RAW_COUNTS = dict(train=95248, validation=32546, test=32309, games=6145)
COUNTS = dict(train=70224, validation=25225, test=25650)


def check_count(frame, expected, name):
    if len(frame) != expected:
        raise ValueError(f'{name}: expected {expected:,} rows, found {len(frame):,}')


def prepare():
    raw = ROOT / 'data/raw'
    processed = ROOT / 'data/processed'
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    missing = [name for name in RAW_FILES.values() if not (raw / name).is_file()]
    if missing:
        print(f'Downloading pinned dataset: {DATASET}', flush=True)
        with TemporaryDirectory(dir=raw) as tmp:
            stage = Path(tmp)
            counts = prepare_research_data(raw_dir=stage)
            if counts != RAW_COUNTS:
                raise ValueError(f'Unexpected raw counts: {counts}')
            for name in missing:
                # Exclusive creation prevents overwriting existing data.
                with (stage / name).open('rb') as source, (raw / name).open('xb') as dest:
                    shutil.copyfileobj(source, dest)
    else:
        print('Reusing existing raw datasets.')
    for key, expected in RAW_COUNTS.items():
        check_count(load_raw_partition(key, raw_dir=raw), expected, key)
    print('Building historical features...', flush=True)
    frames = build_research_features(raw_dir=raw, include_test=True)
    columns = METADATA_COLUMNS + list(FEATURE_COLUMNS) + [TARGET]
    for key, expected in COUNTS.items():
        frame = frames[key]
        check_count(frame, expected, key)
        if list(frame.columns) != columns:
            raise ValueError(f'{key}: unexpected feature schema')
        path = processed / f'nba_{key}.csv'
        if path.exists():
            old = pd.read_csv(path, dtype={'personId': str, 'gameId': str})
            def normalize(df):
                df = df.copy()
                for col in ['personId', 'gameId']:
                    df[col] = df[col].astype(str)
                df['gameDate'] = pd.to_datetime(df['gameDate'])
                return df.sort_values(['personId', 'gameId']).reset_index(drop=True)
            pd.testing.assert_frame_equal(normalize(old), normalize(frame), check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-9)
            print(f'{key}: existing file verified ({expected:,} rows)')
        else:
            with path.open('x') as out:
                frame.to_csv(out, index=False)
            print(f'{key}: created {path.name} ({expected:,} rows)')
    print('DATA PREPARATION COMPLETE — 121,099 prepared observations.')
    print('Launch: python -m streamlit run app.py')


if __name__ == '__main__':
    prepare()
