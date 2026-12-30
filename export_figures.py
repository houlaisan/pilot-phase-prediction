"""Collect the plots of a completed all run. Optionally include the article photo."""
from pathlib import Path
from shutil import copyfile
import argparse

PLOTS = {1:'checks/F1.pdf', 2:'numerical/code/Bridge.pdf',
         4:'returns/horizon.pdf', 5:'returns/F7.pdf', 6:'checks/F5.pdf'}

def collect(run, output, photo=None):
    sources = {f'Figure_{k:02d}.pdf':run / rel for k,rel in PLOTS.items()}
    sources['Figure_03_setup.md'] = Path(__file__).resolve().with_name('TESTBED.md')
    if photo is not None:
        if photo.name != 'Bench.pdf' or not photo.is_file():
            raise ValueError('Expected the Bench.pdf included with the article source')
        sources['Figure_03.pdf'] = photo
    for name, src in sources.items():
        if (output/name).exists():
            raise FileExistsError(output/name)
        if not src.is_file():
            raise FileNotFoundError(src)
    for name, src in sources.items():
        copyfile(src,output/name)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path,help='Completed all output directory')
    cli.add_argument('output',type=Path,help='New export directory')
    cli.add_argument('--photo',type=Path,help='Optional Bench.pdf from a manuscript source folder')
    args=cli.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parent):
        cli.error('Choose a new export directory outside the reproduction package')
    args.output.mkdir(parents=True,exist_ok=False)
    collect(args.run,args.output,args.photo)
