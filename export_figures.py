"""Collect the plots of a completed all run. Export the portable three-panel graphic or the local photo version."""
from pathlib import Path
from shutil import copyfile
import argparse

PLOTS = {1:'checks/F1.pdf', 2:'numerical/code/Bridge.pdf',
         3:'figure3/Figure_03.pdf', 4:'returns/F7.pdf', 5:'checks/F5.pdf'}

def collect(run, output, figure3=None):
    sources = {f'Figure_{k:02d}.pdf':run / rel for k,rel in PLOTS.items()}
    sources['Figure_03_setup.md'] = Path(__file__).resolve().with_name('TESTBED.md')
    if figure3 is not None:
        if figure3.name != 'Fig3.pdf' or not figure3.is_file():
            raise ValueError('Expected the Fig3.pdf included with the article source')
        sources['Figure_03.pdf'] = figure3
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
    cli.add_argument('--figure3',type=Path,help='Optional composite Fig3.pdf from a manuscript source folder')
    args=cli.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parent):
        cli.error('Choose a new export directory outside the reproduction package')
    args.output.mkdir(parents=True,exist_ok=False)
    collect(args.run,args.output,args.figure3)
