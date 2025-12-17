import argparse
from pipeline.run_pipeline import run_pipeline


def parse_args(): 
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--input", type=str, help=" ")
    parser.add_argument("--output", type=str, help=" ")
    parser.add_argument("--dem", type=str, help=" ")
    parser.add_argument("--cn", type=str, help=" ")

    return parser.parse_args()


def main():
    args = parse_args()

    print("\n========= START INFO ==========")
    print(f"--input: {args.input}")
    print(f"--output: {args.output}")
    print(f"--dem: {args.dem}")
    print(f"--cn: {args.cn}")
    print("==============================\n")

    run_pipeline(args.input, args.output, args.dem, args.cn)


if __name__ == '__main__':
    main()




    

    






