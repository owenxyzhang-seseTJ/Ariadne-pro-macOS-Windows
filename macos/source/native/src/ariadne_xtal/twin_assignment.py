"""Work-only assignment at fixed positions after twin-aware P1 assembly."""
from __future__ import annotations
from itertools import combinations, permutations
import copy
import numpy as np
from .twin_patterson import twin_patterson_candidates
from .hybrid_phasing import merge_friedel_intensities
from .scattering import atomic_form_factor, calculated_intensities
from .refinement import refine, RefinementOptions


def _options(labels):
    ids=[j for j,e in enumerate(labels) if e in {'C','N','O','F'}]
    yield labels
    if len({labels[i] for i in ids})<2:
        return
    if len(ids)<=6:
        for option in sorted(set(permutations(labels[i] for i in ids))):
            new=labels.copy()
            for i,e in zip(ids,option):new[i]=e
            if new!=labels:yield new
    else:
        for i,j in combinations(ids,2):
            if labels[i]==labels[j]:continue
            new=labels.copy()
            new[i],new[j]=new[j],new[i]
            yield new


def _profile(fit,work,law,spread):
    """Profile scale and isotropic displacements at fixed coordinates and fraction.

    A weak common-displacement penalty counteracts compensation for label swaps.
    No true displacements or test labels enter the profile.
    """
    atoms=fit.structure.atoms
    labels=[at.element for at in atoms]
    xyz=np.array([at.frac for at in atoms])
    h,y,sigma,_=merge_friedel_intensities(work)
    h,y,sigma=h[::2],y[::2],sigma[::2]
    t=2*np.pi**2*4*fit.structure.cell.stol_sq(h)
    base={e:atomic_form_factor(e,t/(8*np.pi**2)) for e in set(labels)}
    phase=np.exp(2j*np.pi*(np.stack([h,h@law.T])@xyz.T))
    fractions=fit.twin_fractions
    u0=float(np.median([at.u_iso for at in atoms]))
    u0=np.clip(u0,.002,.12)
    def evaluate(f,u):
        amp=phase*(f*np.exp(-t[:,None]*u))
        total=amp.sum(axis=2)
        unit=fractions@(np.abs(total)**2)/sigma
        k=max(1e-10,(unit@(y/sigma))/(unit@unit))
        r=y/sigma-k*unit
        cost=r@r+np.sum(((u-u0)/spread)**2)
        return cost,k,r,amp,total,unit
    rows=[]
    for option in _options(labels):
        f=np.stack([base[e] for e in option],axis=1)
        u=np.full(len(atoms),u0)
        val=evaluate(f,u)
        for _ in range(6):
            cost,k,r,amp,total,unit=val
            cross=np.einsum('k,khi->hi',fractions,(amp*total.conj()[:,:,None]).real)
            J=(-2*k*t/sigma)[:,None]*cross
            J-=unit[:,None]*((unit@J)/(unit@unit))
            H=J.T@J+np.eye(len(u))/spread**2
            du=np.linalg.solve(H,J.T@r-(u-u0)/spread**2)
            trial=np.clip(u+du,.0001,.35)
            v=evaluate(f,trial)
            if v[0]>=cost:break
            u,val=trial,v
            if np.max(abs(du))<1e-6:break
        rows.append((val[0],option,u,val[1]))
    return sorted(rows,key=lambda z:z[0])


def solve_twin_p1(cell,work,selection,elements,law,*,spread=.010,steps=80):
    """Choose a structure, then compare fixed-coordinate light-element alternatives.

    Returns first fit, final unrestrained fit and assignment diagnostics.
    Requires disjoint complete reflection orbits between work and selection.
    """
    law=np.asarray(law)
    if spread<=0 or not np.isfinite(spread):raise ValueError('Positive displacement spread required')
    if len(selection)==0:raise ValueError('Selection set is empty')
    if not np.array_equal(law@law,np.eye(3)):raise ValueError('Expected order-two twin law')
    if any(r.free_flags is not None and np.any(r.free_flags) for r in (work,selection)):
        raise ValueError('Remove audit observations before search')
    def orbit(h):
        v=law@h
        return min(tuple(h),tuple(-h),tuple(v),tuple(-v))
    if set(map(orbit,work.hkl)).intersection(map(orbit,selection.hkl)):
        raise ValueError('Work and selection share reflection orbits')
    proposals=twin_patterson_candidates(cell,work,elements,law)
    def optimize(model,scale,fraction):
        a=float(np.clip(.25 if fraction is None else fraction,1e-5,1-1e-5))
        return refine(model,work,RefinementOptions(max_nfev=steps,scale=max(scale,1e-12),
                      twin_laws=[law],twin_fractions=[1-a,a],refine_twin_fractions=True))
    ranked=[]
    for p in proposals:
        opts=p['likelihood']
        fit=optimize(p['structure'],opts['scale'],opts['fraction'])
        pred=calculated_intensities(fit.structure,selection.hkl,fit.scale,[law],fit.twin_fractions)
        ranked.append((np.mean(((selection.intensity-pred)/selection.sigma)**2),fit))
    first=min(ranked,key=lambda z:z[0])[1]
    rows=_profile(first,work,law,spread)
    _,labels,u,k=rows[0]
    change=labels!=[at.element for at in first.structure.atoms]
    final=first
    if change:
        model=copy.deepcopy(first.structure)
        for i,at in enumerate(model.atoms):
            at.element=labels[i];at.label=f'{labels[i]}{i+1}';at.u_iso=float(u[i])
        final=optimize(model,k,first.twin_fractions[1])
    return first,final,dict(changed=change,options=len(rows),gap=float(rows[1][0]-rows[0][0]) if len(rows)>1 else None,
                           candidates=len(proposals),refits=int(change))
