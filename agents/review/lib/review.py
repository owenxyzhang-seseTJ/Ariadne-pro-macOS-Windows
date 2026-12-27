"""Agent-facing companion to Ariadne Pro. Mirrors the fixed-coordinate C/N/O/F tests.
Inputs are single-model non-H, full occupancy and isotropic, with work data.
No provider access. The calling language model supplies the proposal.
"""
import sys
from pathlib import Path
from contextlib import closing
from collections import Counter
from itertools import product
from copy import deepcopy
import json
import numpy as np
import gemmi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from ariadne.agent.util import artifact_path,read_json,atomic_json
from ariadne.agent.store import Store
from ariadne_xtal.io import read_structure,write_structure,read_reflections
from ariadne_xtal.symmetry import unique_sites
from ariadne_xtal.scattering import atomic_form_factor,structure_factors

root=Path(__file__).resolve().parents[1]
light={'C','N','O','F'}

def read_case(src):
    src=src.resolve()
    if src.is_dir():
        with closing(Store(src)) as db:
            if db.get('build')!='0.8.0-resolution':
                raise ValueError('需要本版 resolve 会话。')
            decision=db.node('select')['result']
            if not decision or not decision.get('model_eligible'):
                raise ValueError('需检查 select 和候选。当前没有可单独提交化学判断的优先模型。')
            best=decision['preferred']
            obs=db.node('evidence')['result']['work']
            if not all(x.get('content_id','').startswith('blake2b-256:') for x in (best['model'],obs)):
                raise ValueError('需要当前版本创建的会话。')
            case=dict(model=artifact_path(src,best['model']),work=artifact_path(src,obs),
                      fraction=best['fraction'],twin_law=best['matrix'])
    else:
        case=read_json(src)
        for key in ['work','model','reserved']:
            if key in case:case[key]=(src.parent/case[key]).resolve()
    m=read_structure(case['model'])
    r=read_reflections(case['work'])
    if r.free_flags is not None and np.any(r.free_flags):
        raise ValueError('请只传入工作反射。')
    if any(at.element in ('H','D') or at.occupancy!=1 or at.u_aniso is not None or
           at.f_prime!=0 or at.f_double_prime!=0 or not .0003<=at.u_iso<=.2 for at in m.atoms):
        raise ValueError('此固定坐标打分需要已确认的全占位非氢模型，使用中性散射因子和 0.0003–0.20 Å² 范围内的 Uiso。请保留原始模型。')
    alpha=float(case.get('fraction',0))
    law=case.get('twin_law')
    if (law is None and alpha!=0) or not 0<=alpha<=1:
        raise ValueError('孪晶分数或孪晶律缺失或无效。')
    T=np.array(law,dtype=float) if law is not None else None
    if T is not None:
        G=m.cell.reciprocal.T@m.cell.reciprocal
        if T.shape!=(3,3) or not np.array_equal(T,np.rint(T)) or abs(round(np.linalg.det(T)))!=1 or not np.allclose(T.T@G@T,G,rtol=1.e-5,atol=1.e-9):
            raise ValueError('该孪晶律与重合的整数倒易点阵不相容。')
        T=T.astype(int)
    return m,r,T,alpha,case.get('reserved')

def geometry(m):
    return [np.array([pos for pos,_ in unique_sites(m,a)]) for a in m.atoms]

def summarize(m):
    sites=geometry(m)
    tags=[f'{a.element}{j+1}' for j,a in enumerate(m.atoms)]
    idx=np.repeat(np.arange(len(tags)),list(map(len,sites)))
    images=np.array(list(product((-1,0,1),repeat=3)))
    mat=m.cell.matrix
    xyz=(np.vstack(sites)[None,:,:]+images[:,None,:]).reshape(-1,3)@mat.T
    d,j=cKDTree(xyz).query((np.stack([a.frac for a in m.atoms])%1)@mat.T,k=13)
    records=[]
    metal=[gemmi.Element(a.element).is_metal for a in m.atoms]
    for i,at in enumerate(m.atoms):
        pairs=[(float(dist),idx[k%len(idx)])for dist,k in zip(d[i],j[i]) if dist>.12][:9]
        contacts=' '.join(f'{tags[z]}@{dist:.3f}' for dist,z in pairs if dist<(3.0 if metal[i] or metal[z] else 1.90))
        records.append(f'{tags[i]} x{len(sites[i])} U{at.u_iso:.4f} '+contacts)
    return records

def amplitude(m,h,T,alpha):
    if T is None:return abs(structure_factors(m,h))
    a,b=np.split(structure_factors(m,np.vstack([h,h@T.T])),2)
    return np.sqrt((1-alpha)*abs(a)**2+alpha*abs(b)**2)

def metrics(m,r,T,alpha,scale=None):
    y=np.sqrt(np.maximum(r.intensity,0))
    fc=amplitude(m,r.hkl,T,alpha)
    if not y.sum()>0 or not fc@fc>0:raise ValueError('没有可用于振幅比较的观测。')
    if scale is None:scale=float(y@fc/(fc@fc))
    if not scale>0:raise ValueError('振幅尺度无效。')
    diff=y-scale*fc
    return dict(n=len(y),R1=float(np.abs(diff).sum()/y.sum()),relative_L2=float(np.linalg.norm(diff)/np.linalg.norm(y)),
                amplitude_scale=scale,at_bound=sum(int(a.u_iso<.00035 or a.u_iso>.1999) for a in m.atoms))

def prompt(src,route=False):
    m,r,T,alpha,_=read_case(src)
    if route:
        u=np.array([a.u_iso for a in m.atoms])
        lab=np.array([a.element for a in m.atoms])
        num=Counter()
        for a,p in zip(m.atoms,geometry(m)):num[a.element]+=len(p)
        s=metrics(m,r,T,alpha)
        rec=dict(id='1',cell_counts=dict(num),work=len(r),weak_fraction=round(float(np.mean(r.intensity<2*r.sigma)),3),
                 models=1,R1=round(s['R1'],4),relative_L2=round(s['relative_L2'],4),
                 U_min_median_max=np.quantile(u,[0,.5,1]).round(4).tolist(),at_bound=s['at_bound'],
                 by_element={e:[int(sum(lab==e)),*np.quantile(u[lab==e],[0,1]).round(4).tolist()] for e in sorted(set(lab))})
        f='01_retry.txt'
    else:
        rec={'id':'1','sites':summarize(m)}
        f='02_swap.txt' if T is None else '03_twin.txt'
    return (root/'prompts'/f).read_text()+json.dumps([rec],separators=(',',':'))

def labels_after(m,answer,twin):
    initial=[a.element for a in m.atoms]
    mult=list(map(len,geometry(m)))
    if not isinstance(answer,list) or len(answer)!=1 or not isinstance(answer[0],dict):
        raise ValueError('需要只含一条提案的 JSON 数组。')
    item=answer[0]
    if not isinstance(item.get('evidence'),str) or not item['evidence'].strip():
        raise ValueError('需要给出提案的化学依据。')
    if twin:
        updated=item.get('labels')
        if 'swaps' in item or not isinstance(updated,list) or len(updated)!=len(initial) or not all(type(v)==str for v in updated):
            raise ValueError('双畴模型需按输入顺序逐位返回完整 labels。')
    else:
        updated=initial.copy()
        if 'labels' in item or str(item.get('id'))!='1' or not isinstance(item.get('swaps'),list):
            raise ValueError('提案需包含 id 1 和 swaps 列表。')
        seen=set()
        for pair in item['swaps']:
            if not isinstance(pair,list) or len(pair)!=2 or not all(type(i)==int and 1<=i<=len(initial) for i in pair):
                raise ValueError('位点编号必须为范围内从 1 开始的整数。')
            i,j=[v-1 for v in pair]
            if i==j or seen&{i,j} or mult[i]!=mult[j] or initial[i]==initial[j]:
                raise ValueError('交换必须在等重数、元素不同且未被使用的位点间完成。')
            updated[i],updated[j]=updated[j],updated[i]
            seen.update([i,j])
    if any(a!=b and (a not in light or b not in light) for a,b in zip(initial,updated)):
        raise ValueError('只允许 C/N/O/F 指认更改。')
    if Counter(zip(mult,initial))!=Counter(zip(mult,updated)):
        raise ValueError('元素计数与位点重数不守恒。')
    return updated

def refit(m,r,T,alpha,labels):
    h=r.hkl if T is None else np.vstack([r.hkl,r.hkl@T.T])
    q=np.sum((h@m.cell.reciprocal.T)**2,axis=1)
    v=-2*np.pi**2*q
    col=[np.exp(2j*np.pi*h@p.T).sum(1)*atomic_form_factor(e,q/4) for e,p in zip(labels,geometry(m))]
    base=np.column_stack(col)
    fo=np.sqrt(np.maximum(r.intensity,0))
    u=[a.u_iso for a in m.atoms]
    def calc(t):
        f=base*np.exp(v[:,None]*t[None,1:])
        F=f.sum(axis=1)
        b=abs(F)**2
        grad=(f*F.conj()[:,None]).real*v[:,None]
        if T is not None:
            x,y=np.split(b,2)
            b=(1-alpha)*x+alpha*y
            p,q1=np.split(grad,2)
            grad=(1-alpha)*p+alpha*q1
        amp=np.sqrt(b)
        return t[0]*amp,np.column_stack([amp,t[0]*grad/np.maximum(amp[:,None],1.e-12)])
    t0=np.r_[1.,u]
    fc=calc(t0)[0]
    scale=(fo@fc)/(fc@fc)
    fit=least_squares(lambda x:calc(x)[0]-fo/scale,t0,jac=lambda x:calc(x)[1],
          bounds=(np.r_[.1,np.full(len(u),.0003)],np.r_[5.,np.full(len(u),.2)]),max_nfev=10,ftol=2.e-6)
    candidate=deepcopy(m)
    for i,(a,e,ui) in enumerate(zip(candidate.atoms,labels,fit.x[1:]),1):
        a.label=e+str(i)
        a.element=e
        a.u_iso=float(ui)
    return candidate,dict(evaluations=int(fit.nfev),converged=bool(fit.success))

def apply(src,answer,dest,source='caller_proposal'):
    m,r,T,alpha,reserved=read_case(src)
    reply=read_json(answer)
    labels=labels_after(m,reply,T is not None)
    changes=[dict(site=i,old=a.element,new=e) for i,(a,e) in enumerate(zip(m.atoms,labels),1) if a.element!=e]
    before=metrics(m,r,T,alpha)
    if changes:
        candidate,details=refit(m,r,T,alpha,labels)
        after=metrics(candidate,r,T,alpha)
        delta=after['relative_L2']-before['relative_L2']
        passed=delta<=.003 and after['at_bound']<=before['at_bound']
        action='accepted' if passed else 'rejected'
    else:
        candidate,after,delta,passed,action,details=m,before,0.,False,'kept',dict(evaluations=0)
    final=candidate if passed else m
    result=dict(source=source,decision=action,site_count=len(labels),proposed_changes=changes,
        changed_sites=len(changes) if passed else 0,work_before=before,work_proposal=after,
        delta_L2=delta,fit=details,twin_law=None if T is None else T.tolist(),second_fraction=alpha)
    dest=dest.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    atomic_json(dest/'proposal.json',reply)
    write_structure(final,dest/'model.cif')
    if changes:write_structure(candidate,dest/'proposal.cif')
    frozen=read_structure(dest/'model.cif')
    if [a.element for a in frozen.atoms]!=[a.element for a in final.atoms] or not np.allclose([a.frac for a in frozen.atoms],[a.frac for a in m.atoms],atol=1.e-10,rtol=0):
        raise RuntimeError('CIF 回读不一致。')
    atomic_json(dest/'decision.json',result)
    # Session audit has its own frozen model. Only the separate example datasets
    # have an independent reserved file for this fixed-coordinate comparison.
    if reserved is not None:
        test=read_reflections(reserved)
        if set(map(tuple,test.hkl))&set(map(tuple,r.hkl)):
            raise ValueError('工作集与验证集存在重复反射。')
        report={'n':len(test),'R1_before':metrics(m,test,T,alpha,before['amplitude_scale'])['R1'],
                'R1_final':metrics(frozen,test,T,alpha,(after if passed else before)['amplitude_scale'])['R1']}
        atomic_json(dest/'reserved_result.json',report)
        result['reserved']=report
    return dict(decision=action,changed_sites=result['changed_sites'],delta_L2=delta,model=str(dest/'model.cif'),
                source=source,**({'reserved':result['reserved']} if 'reserved' in result else {}))

if __name__=='__main__':
    try:
        cmd=sys.argv[1]
        if cmd in ('review','route') and len(sys.argv)==3:
            print(prompt(Path(sys.argv[2]),cmd=='route'))
        elif cmd=='apply' and len(sys.argv)==5:
            print(json.dumps(apply(*map(Path,sys.argv[2:])),ensure_ascii=False,indent=2))
        else:raise ValueError('用法为 review 路径、route 路径或 apply 路径 提案.json 新目录。')
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as e:
        raise SystemExit(f'Ariadne Pro · {e}')
