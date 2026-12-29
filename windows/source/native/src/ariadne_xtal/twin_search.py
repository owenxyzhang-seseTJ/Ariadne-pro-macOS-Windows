"""Opt-in command for P1 twin search on signed HKLF4 or native JSON data."""
import argparse
import json
from pathlib import Path
import numpy as np
from .autonomy import evidence_partition
from .model import Cell
from .io import read_reflections,write_structure
from .scattering import calculated_intensities,validate_twin_laws
from .twin_assignment import solve_twin_p1


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reflections',type=Path)
    p.add_argument('--cell',nargs=6,type=float,required=True)
    p.add_argument('--elements',nargs='+',required=True,help='All sites in the P1 cell, with repetitions')
    p.add_argument('--law',nargs=9,type=int,required=True,help='Order-two reciprocal law in row-major order')
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--out',type=Path,required=True,help='New directory')
    p.add_argument('--wavelength',type=float,required=True)
    args=p.parse_args(argv)
    cell=Cell(*args.cell)
    law=np.asarray(args.law).reshape(3,3)
    validate_twin_laws([law],[.5,.5],cell)
    if not np.isfinite(args.wavelength) or args.wavelength<=0:p.error('Invalid wavelength')
    if args.out.exists():p.error('Choose a new output directory')
    obs=read_reflections(args.reflections)
    roles=evidence_partition(obs,rotations=[law.T],seed=args.seed)['roles']
    w,s,a=[obs.subset(roles==tag) for tag in ('work','selection','audit')]
    _,fit,stats=solve_twin_p1(cell,w,s,args.elements,law)
    pred=calculated_intensities(fit.structure,a.hkl,fit.scale,[law],fit.twin_fractions)
    stats.update(work=len(w),selection=len(s),audit=len(a),seed=args.seed,law=law.tolist(),
                 scale=float(fit.scale),fractions=fit.twin_fractions.tolist(),converged=bool(fit.success),
                 message=fit.message,warnings=fit.warnings,
                 audit_rmse_sigma=float(np.sqrt(np.mean(((pred-a.intensity)/a.sigma)**2))))
    fit.structure.wavelength=args.wavelength
    args.out.mkdir(parents=True)
    write_structure(fit.structure,args.out/'model.cif')
    np.savez(args.out/'split.npz',hkl=obs.hkl,role=roles)
    (args.out/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(json.dumps(stats,allow_nan=False))
    return 0 if fit.success else 2

if __name__=='__main__':
    raise SystemExit(main())
