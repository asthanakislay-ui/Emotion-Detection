from pathlib import Path
from loguru import logger
from tqdm import tqdm
import typer

from emotion_detection.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "dataset.csv",
    output_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
):
    # Download raw tweet dataset from URL
    url = (
        "https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/"
        "main/tweet_emotions.csv"
    )
    try:
        df = __import__('pandas').read_csv(url)
    except Exception as exc:
        raise Exception(f"Failed to download dataset from {url}: {exc}") from exc

    missing = {"tweet_id", "sentiment"} - set(df.columns)
    if missing:
        raise Exception(f"Dataset missing required columns: {missing}")
    df.to_csv(output_path, index=False)
    logger.info("Dataset saved to %s", output_path)


if __name__ == "__main__":
    app()
