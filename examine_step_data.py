import json
from pathlib import Path

import click
import tiktoken

from ddp_train import download_dataset, load_dataset


@click.command()
@click.argument("run")
@click.argument("datasets_dir_path")
@click.argument("global_step", type=int)
@click.option("--nproc_per_node", default=1, type=int)
def main(run, datasets_dir_path, global_step, nproc_per_node):
    run_dir = Path(__file__).resolve().parent / "runs" / run
    if not run_dir.is_dir():
        raise Exception(f"Could not find run dir {run_dir}")

    model_conf_file = run_dir / "model.json"
    if not model_conf_file.is_file():
        raise Exception(f"Could not find model config in {model_conf_file}")
    with open(model_conf_file, "r") as f:
        model_conf = json.load(f)

    train_conf_file = run_dir / "train.json"
    if not train_conf_file.is_file():
        raise Exception(f"Could not find train config in {train_conf_file}")
    with open(train_conf_file, "r") as f:
        train_conf = json.load(f)

    datasets_dir = Path(datasets_dir_path)
    dataset_name = train_conf["dataset"]
    dataset_dir = datasets_dir / dataset_name
    if not datasets_dir.exists():
        datasets_dir.mkdir()
    if not datasets_dir.is_dir():
        raise Exception(f"{datasets_dir_path} is not a directory")
    download_dataset(dataset_dir, dataset_name)

    gradient_accumulation_steps = train_conf.get("gradient_accumulation_steps", 1)
    train_ds = load_dataset(
        dataset_dir, "train",
        train_conf["min_train_tokens"], train_conf["start_train_token"],
        nproc_per_node, train_conf["microbatch_size"],
        gradient_accumulation_steps,
        model_conf["context_length"]
    )

    tokenizer = tiktoken.get_encoding("gpt2")

    for rank in range(nproc_per_node):
        print(f"Rank {rank!r}")
        for accumulation_step in range(gradient_accumulation_steps):
            print(f"Accumulation step {accumulation_step!r}")
            inputs, _ = train_ds[((global_step * gradient_accumulation_steps) + accumulation_step) * nproc_per_node + rank]
            batch_size, _ = inputs.shape
            for item in range(batch_size):
                print(f"{item}: {tokenizer.decode(inputs[item].tolist())}")


if __name__ == "__main__":
    main()
