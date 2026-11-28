"""Execute the actual submitted analysis steps with an authorized local dataset."""
from pathlib import Path
import argparse,os


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True,help='Original authorized course ZIP, stored outside Git')
    args=parser.parse_args()
    dataset=args.dataset.expanduser().resolve()
    if not dataset.is_file():raise FileNotFoundError(dataset)
    root=Path(__file__).resolve().parents[1]
    os.environ['COMPANY_A_DATASET']=str(dataset)
    os.chdir(root)
    namespace={'__name__':'__main__'}
    for path in sorted((root/'src/workflow').glob('step_*.py')):
        print('Executing',path.name,flush=True)
        exec(compile(path.read_text(),str(path),'exec'),namespace)


if __name__=='__main__':main()
