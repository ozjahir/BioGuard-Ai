from pathlib import Path

dataset = Path("data/GSE42568_series_matrix.txt")

print("Dataset exists:", dataset.exists())

if dataset.exists():
    print("File size:", round(dataset.stat().st_size / (1024**2), 2), "MB")

    with dataset.open("r", encoding="utf-8") as file:
        for _ in range(10):
            line = file.readline()
            if not line:
                break
            print(line[:200].rstrip())