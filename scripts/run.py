import argparse
from pathlib import Path
from app.vision import train, evaluate

p = argparse.ArgumentParser()
p.add_argument("command", choices=["train", "evaluate"])
p.add_argument("--data", default="data")
p.add_argument("--category", default="sheet_metal")
p.add_argument("--output", default=None)
p.add_argument("--max-images", type=int, default=137)
args = p.parse_args()
out = args.output or str(Path("artifacts") / args.category)
print(train(args.data, args.category, out, max_images=args.max_images) if args.command == "train" else evaluate(args.data, args.category, out))
