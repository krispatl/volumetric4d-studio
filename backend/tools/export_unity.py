"""Create a self-contained Unity/Pico ZIP without modifying the source capture."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.unity_export import unity_bundle,BUDGETS,ACTIVE_BUDGETS


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',choices=[*BUDGETS,*ACTIVE_BUDGETS],default='pico-active-64k')
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Choose a fresh ZIP path; existing evidence is retained')
    payload=unity_bundle(args.model,args.profile)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as stream:stream.write(payload)
    print(f'{args.profile}: {len(payload):,} bytes -> {args.output}')
