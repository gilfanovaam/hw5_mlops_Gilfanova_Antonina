import pandas as pd
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split


def load_params(params_path: Path):
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params(Path("params.yaml"))

    test_size = params["prepare"]["test_size"]
    random_state = params["prepare"]["random_state"]

    raw_path = Path("data/raw/iris.csv")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["variety"]  # <── тут было 'target'
    )

    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)


if __name__ == "__main__":
    main()
