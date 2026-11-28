from src.data_loader import (
    DATASET,
    load_raw_partition,
    clean_nba_data,
    filter_participants
)

# Test 1: Import
print("Import successful!")
print("Dataset:", DATASET)

# Test 2: Load data
train_raw = load_raw_partition("train")
print("Original records:", len(train_raw))

# Test 3: Clean data
train_clean = clean_nba_data(train_raw)
print("Cleaned records:", len(train_clean))

# Test 4: Filter participants
train_eligible, ambiguous_records = filter_participants(
    train_clean
)

print("Eligible records:", len(train_eligible))
print("Excluded records:", len(train_raw) - len(train_eligible))
print("Ambiguous records:", len(ambiguous_records))

print("Data loader test completed!")
