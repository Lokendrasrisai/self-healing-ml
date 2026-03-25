from src.data_generation import generate_all_data
from src.monitor import process_batches
from src.train import train_baseline


def run_all():
    generate_all_data()
    train_baseline()
    process_batches()


if __name__ == "__main__":
    run_all()
