import argparse
from workflow import load_config, evaluation

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    args = p.parse_args()
    result = evaluation(
        load_config(args.config), lambda x: print(x["message"], flush=True)
    )
    for row in result["rows"]:
        print(row["stage"], {k: row[k] for k in ["games", "wins", "draws", "losses"]})
    print(f"用时 {result['seconds']:.2f} 秒。")
