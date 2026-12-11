import argparse
import json
import math
import sys
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from core.orchestrator import run_analysis

def main():
    parser = argparse.ArgumentParser(description="Multi-Modal Deepfake Detection API")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", "-o", type=str, default="report.json", help="Path to output JSON report")
    parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")
    
    args = parser.parse_args()
    
    input_path = ROOT / args.input
    if not input_path.exists():
        print(f"Error: Input file {args.input} does not exist.")
        sys.exit(1)
        
    try:
        report = run_analysis(str(input_path), args.config)

        # NaN (modality unavailable) is not valid JSON — emit null instead
        report = {k: (None if isinstance(v, float) and math.isnan(v) else v)
                  for k, v in report.items()}

        output_path = ROOT / args.output
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)
            
        print(f"\nAnalysis complete. Report saved to {args.output}")
        print(json.dumps(report, indent=4))
        
    except Exception as e:
        print(f"An error occurred during analysis: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
