"""Create a deterministic evenly spaced session sample from prepared RetailRocket JSONL."""
import argparse
from pathlib import Path

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',default='data/processed/retailrocket_sample_20000.jsonl'); ap.add_argument('--limit',type=int,default=20000); args=ap.parse_args()
 src=Path(args.input); dst=Path(args.output)
 with src.open(encoding='utf-8') as f: total=sum(1 for line in f if line.strip())
 if total<args.limit: raise SystemExit(f'Input has only {total} records; requested {args.limit}')
 stride=max(1,total//args.limit); kept=0
 dst.parent.mkdir(parents=True,exist_ok=True)
 with src.open(encoding='utf-8') as fi,dst.open('w',encoding='utf-8') as fo:
  for index,line in enumerate(fi):
   if line.strip() and index%stride==0 and kept<args.limit:
    fo.write(line); kept+=1
 print({'input_records':total,'stride':stride,'sample_records':kept,'output':str(dst)})
if __name__=='__main__':main()
