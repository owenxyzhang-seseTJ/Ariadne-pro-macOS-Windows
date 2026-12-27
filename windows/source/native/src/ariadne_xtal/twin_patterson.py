"""Composition-constrained P1 search using the residual of an overlapping twin.

Only work data enter this module. A single reference atom sets the origin.
Atomic updates keep the two domain amplitudes separate. The map is the
linear term in the reduction of squared intensity error on adding one atom.
"""
from __future__ import annotations

import gemmi
import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter

from .hybrid_phasing import merge_friedel_intensities
from .model import Atom, Structure
from .scattering import atomic_form_factor, validate_twin_laws
from .twin_diagnostics import twin_screen


class _Assembly:
    def __init__(self, cell, work, elements, law, coupled):
        validate_twin_laws([law], [.5, .5], cell)
        self.cell = cell
        self.law = np.asarray(law, dtype=int)
        self.coupled = coupled
        if len(elements)<2:
            raise ValueError('Two or more atoms required')
        self.el = sorted(elements, key=lambda e: -gemmi.Element(e).atomic_number)
        h, y, s, _ = merge_friedel_intensities(work)
        h = h[::2]
        self.h = np.stack((h, h@self.law.T))
        self.y, self.s = y[::2], s[::2]
        self.q = 4*cell.stol_sq(h)
        f = np.asarray([atomic_form_factor(e, self.q) for e in self.el])
        # Wilson envelope from work observations. Include every signed reading.
        power = (f*f).sum(axis=0)
        if len(h)<20:
            raise ValueError('At least 20 merged observations required')
        bins = np.array_split(np.argsort(self.q), min(12,len(h)//12))
        xx = np.array([self.q[t].mean() for t in bins])
        yy = np.array([self.y[t].sum()/power[t].sum() for t in bins])
        valid = yy>0
        if valid.sum()<2 or np.ptp(xx[valid])<1e-8:
            raise ValueError('Insufficient resolution range to fit a Wilson envelope')
        slope, intercept = np.polyfit(xx[valid], np.log(yy[valid]), 1)
        self.u = float(np.clip(-slope/(4*np.pi**2), .003, .075))
        self.f = f * np.exp(-2*np.pi**2*self.u*self.q)
        self.total = (self.f**2).sum(axis=0)
        self.k = float(np.exp(intercept))
        self.grid = tuple(fft.next_fast_len(int(4*v+3)) for v in np.max(abs(self.h),axis=(0,1)))
        if np.prod(self.grid)>4_000_000:
            raise ValueError('Patterson grid too large')
        self.ids = np.ravel_multi_index((self.h % self.grid).reshape(-1,3).T, self.grid)
        self.phase = 2j*np.pi*self.h

    def evaluate(self, x, ids):
        amps = np.exp(self.phase@x.T) * self.f[ids].T
        F = amps.sum(axis=-1)
        unseen = np.maximum(self.total-(self.f[ids]**2).sum(axis=0),0.)
        p = abs(F)**2 + unseen
        # Unplaced atoms contribute variance as well as their expected self term.
        w = 1/(self.s**2+self.k**2*(1.5*unseen*self.total+.001*self.total**2))
        normal = (p*w)@p.T
        rhs = p@(w*self.y)
        if not self.coupled:
            b = np.array([max(rhs[0]/normal[0,0],1e-12),0.])
        elif abs(np.linalg.det(normal))<1e-10*normal[0,0]*normal[1,1]:
            b = np.full(2,max(.5*rhs[0]/normal[0,0],1e-12))
        else:
            b = np.linalg.solve(normal,rhs)
            if min(b)<0:
                j = np.argmax(rhs/np.sqrt(normal.diagonal()))
                b[:] = 0
                b[j] = max(rhs[j]/normal[j,j],1e-12)
        r = self.y-b@p
        return float(r@(w*r)), r, w, b, F, amps

    def relax(self, x, ids, steps):
        current = self.evaluate(x,ids)
        for _ in range(steps):
            err,r,w,b,F,amps = current
            deriv = -4*np.pi*(F.conj()[:,:,None]*amps[:,:,1:]).imag
            J = sum(b[k]*deriv[k,:,:,None]*self.h[k,:,None,:] for k in range(2)).reshape(len(r),-1)
            H = (J.T*w)@J
            H.flat[::len(H)+1] += max(1e-9, .002*np.max(H.diagonal()))
            dx = np.linalg.solve(H, J.T@(w*r)).reshape(-1,3)
            if np.max(abs(dx))<1e-5: break
            xn = x.copy()
            xn[1:] += dx
            trial = self.evaluate(xn,ids)
            if trial[0]>=err: break
            x,current = xn%1,trial
        return current[0],x

    def extend(self, x, ids, j, peaks):
        _,r,w,b,F,_ = self.evaluate(x,ids)
        coef = (b[:,None]*F.conj()*self.f[j]*w*r).ravel()
        spec = np.zeros(self.grid,complex)
        np.add.at(spec.ravel(),self.ids,coef)
        score = fft.ifftn(spec).real
        ijk = np.argwhere(score==maximum_filter(score,3,mode='wrap'))
        pts = ijk[np.argsort(-score[tuple(ijk.T)])[:peaks+len(x)+8]]/np.array(self.grid)
        delta = pts[:,None,:]-x[None,:,:]
        dist = np.linalg.norm((delta-np.rint(delta))@self.cell.matrix.T,axis=-1)
        pts = pts[np.min(dist,axis=1)>.68]
        for point in pts[:peaks]:
            yield np.vstack((x,point))

    def search(self, width, peaks):
        beam = [np.zeros((1,3))]
        for j in range(1,len(self.el)):
            ids = list(range(j))
            full = ids+[j]
            trial = [v for x in beam for v in self.extend(x,ids,j,peaks)]
            if not trial: raise RuntimeError('No separated maximum')
            scored = sorted(((self.evaluate(x,full)[0],x) for x in trial),key=lambda p:p[0])
            polished = [self.relax(x,full,5) for _,x in scored[:max(2*width,6)]]
            beam = []
            last = -np.inf
            for err,x in sorted(polished,key=lambda p:p[0]):
                if err-last < 1e-7*max(err,1.): continue
                last = err
                beam.append(x)
                if len(beam)==width: break
        return beam

    def relabel(self, x):
        ids = list(range(len(x)))
        err,x = self.relax(x,ids,5)
        for _ in range(3):
            swaps=[]
            for i in range(1,len(x)):
                for j in range(i+1,len(x)):
                    if self.el[i]==self.el[j]: continue
                    z=x.copy()
                    z[[i,j]]=x[[j,i]]
                    swaps.append((self.evaluate(z,ids)[0],z))
            if not swaps: break
            e,z=min(swaps,key=lambda q:q[0])
            if e>=err: break
            err,x=self.relax(z,ids,5)
        return x


def twin_patterson_candidates(cell, work, elements, law, *, width=4, peaks=6, keep=3,
                              coupled=True, relabel=True):
    """Build P1 candidates from signed data, exact cell counts and an integral twin law.

    Return the same proposal fields used by AriadneXL two-domain refinement.
    Assumes Friedel equivalence, full occupancy and real form factors.
    """
    if any(not isinstance(x,int) or x<1 for x in (width,peaks,keep)):
        raise ValueError('Search budgets must be positive integers')
    obj = _Assembly(cell,work,elements,law,coupled)
    models = []
    for j,x in enumerate(obj.search(width,peaks)):
        if relabel: x=obj.relabel(x)
        atoms=[Atom(f'{e}{i+1}',e,t%1,u_iso=obj.u) for i,(t,e) in enumerate(zip(x,obj.el))]
        model=Structure(cell,atoms)
        fit=twin_screen(model,work,[law])['rows'][1]
        models.append(dict(structure=model,trial=j,likelihood=fit))
    return sorted(models,key=lambda v:v['likelihood']['chi_square'])[:keep]
