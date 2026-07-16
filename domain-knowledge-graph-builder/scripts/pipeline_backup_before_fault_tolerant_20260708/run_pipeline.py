import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print("Running:", " ".join(str(x) for x in cmd))
    subprocess.check_call(cmd)


def main():
    parser = argparse.ArgumentParser(description="Run the full four-step domain knowledge graph pipeline.")
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    step1 = out_dir / "step1_relevant_sentences.json"
    step2 = out_dir / "step2_filtered_refined_sentences.json"
    step3 = out_dir / "step3_initial_cypher_entities.json"

    run([sys.executable, script_dir / "step1_extract_relevant_sentences.py", "--pdf-dir", args.pdf_dir, "--config", args.config, "--out-dir", args.out_dir])
    run([sys.executable, script_dir / "step2_filter_refine_sentences.py", "--input", step1, "--config", args.config, "--out-dir", args.out_dir, "--batch-size", args.batch_size])
    run([sys.executable, script_dir / "step3_initial_cypher_entities.py", "--input", step2, "--config", args.config, "--out-dir", args.out_dir])
    run([sys.executable, script_dir / "step4_standardize_entities_unify_cypher.py", "--input", step3, "--config", args.config, "--out-dir", args.out_dir])


if __name__ == "__main__":
    main()
