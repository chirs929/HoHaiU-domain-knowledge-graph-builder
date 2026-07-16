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
    parser.add_argument("--chunk-size", type=int, default=12000)
    parser.add_argument("--overlap", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="Skip steps whose expected output file already exists.")
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    step1 = out_dir / "step1_relevant_sentences.json"
    step2 = out_dir / "step2_filtered_refined_sentences.json"
    step3 = out_dir / "step3_initial_cypher_entities.json"
    step4 = out_dir / "step4_Final_Cypher_Entities.json"

    if not (args.resume and step1.exists()):
        run([sys.executable, script_dir / "step1_extract_relevant_sentences.py", "--pdf-dir", args.pdf_dir, "--config", args.config, "--out-dir", args.out_dir, "--chunk-size", str(args.chunk_size), "--overlap", str(args.overlap)])
    else:
        print(f"Skipping Step 1 because {step1} exists.")

    if not (args.resume and step2.exists()):
        run([sys.executable, script_dir / "step2_filter_refine_sentences.py", "--input", step1, "--config", args.config, "--out-dir", args.out_dir, "--batch-size", str(args.batch_size)])
    else:
        print(f"Skipping Step 2 because {step2} exists.")

    if not (args.resume and step3.exists()):
        run([sys.executable, script_dir / "step3_initial_cypher_entities.py", "--input", step2, "--config", args.config, "--out-dir", args.out_dir])
    else:
        print(f"Skipping Step 3 because {step3} exists.")

    if not (args.resume and step4.exists()):
        run([sys.executable, script_dir / "step4_standardize_entities_unify_cypher.py", "--input", step3, "--config", args.config, "--out-dir", args.out_dir])
    else:
        print(f"Skipping Step 4 because {step4} exists.")


if __name__ == "__main__":
    main()
