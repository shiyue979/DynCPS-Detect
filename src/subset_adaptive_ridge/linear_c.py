"""Static masked coordinates and continuous-time coupled factor filters."""
import numpy as np
from numba import njit

from replay_b import summaries


def pca_fit(x, rank):
    observed = np.isfinite(x)
    filled = np.where(observed,x,0.).astype(float)
    for _ in range(5):
        _,_,v = np.linalg.svd(filled,full_matrices=False)
        basis = v[:rank].T
        filled = np.where(observed,x,(filled@basis)@basis.T)
    return basis


def posterior_factor(x, basis):
    known = np.isfinite(x)
    z = np.where(known,x,0.)
    lhs = np.einsum("ni,ij,ik->njk",known.astype(float),basis,basis,optimize=True)
    lhs += np.eye(basis.shape[1])[None]*.05
    factors = np.linalg.solve(lhs,(z@basis)[...,None])[...,0]
    return np.where(known.any(1)[:,None],factors,np.nan)


def static_fit(x, device):
    z = np.nan_to_num(x,nan=0.)
    mask = np.isfinite(x)
    ridge = {}
    for j in range(x.shape[1]):
        other = np.flatnonzero(device!=device[j])
        use = mask[:,j]&(mask[:,other].sum(1)>=3)
        design = np.column_stack((np.ones(use.sum()),z[use][:,other],mask[use][:,other]))
        offset = np.eye(design.shape[1])*3.
        offset[0,0]=1e-8
        coeff = np.linalg.solve(design.T@design+offset,design.T@x[use,j])
        ridge[j]=(other,coeff)
    return dict(ridge=ridge,basis=pca_fit(x,3),device=device)


def static_features(x, model):
    z=np.nan_to_num(x,nan=0.)
    known=np.isfinite(x)
    ridge=np.full(x.shape,np.nan)
    cross=np.full(x.shape,np.nan)
    basis=model["basis"]
    for j,(other,weights) in model["ridge"].items():
        q=known[:,j]&(known[:,other].sum(1)>=3)
        pred=np.column_stack((np.ones(len(x)),z[:,other],known[:,other]))@weights
        ridge[q,j]=x[q,j]-pred[q]
    for device in np.unique(model["device"]):
        target=model["device"]==device
        peers=~target
        g=posterior_factor(x[:,peers],basis[peers])
        cross[:,target]=x[:,target]-g@basis[target].T
    factors=posterior_factor(x,basis)
    return dict(Ridge=np.column_stack((summaries(ridge),summaries(np.abs(ridge)))),
                PCA=np.column_stack((factors,summaries(cross),summaries(np.abs(cross)))))


def block_fit(x, roster, columns, rank):
    prior=roster["archive_dynamics"][columns]
    multiple=(roster["archive_scale"][columns]/roster["scale"][columns])**2
    # Archived families were chosen on local normal Fit, with separate RW/OU/LLT.
    tau=np.where(np.isfinite(prior[:,0]),prior[:,0],0.)
    noise=np.clip(np.nan_to_num(prior[:,1]*multiple,nan=.003),1e-6,.05)
    measure=np.clip(np.nan_to_num(prior[:,2]*multiple,nan=.02),.003,1.)
    basis=pca_fit(x[:,columns],rank)
    g=posterior_factor(x[:,columns],basis)
    factor_q=np.clip(np.nanmedian(np.diff(g,axis=0)**2,axis=0)/.455,1e-4,.03)
    return dict(columns=np.array(columns),basis=basis,tau=tau,q=noise,R=measure,factor_q=factor_q)


@njit(cache=True)
def step(m,p,tau,q,common_q,dt):
    n=len(tau)
    k=len(common_q)
    decay=np.ones(len(m))
    noise=np.zeros(len(m))
    for j in range(k):
        decay[j]=np.exp(-dt/180.)
        noise[j]=-common_q[j]*90.*np.expm1(-dt/90.)
    for j in range(n):
        i=k+j
        v=k+n+j
        if tau[j]<0:
            m[i]+=dt*m[v]
            for u in range(len(m)):
                p[i,u]+=dt*p[v,u]
            for u in range(len(m)):
                p[u,i]+=dt*p[u,v]
        elif tau[j]>0:
            decay[i]=np.exp(-dt/tau[j])
            noise[i]=-q[j]*tau[j]/2.*np.expm1(-2.*dt/tau[j])
        else:
            noise[i]=q[j]*dt
    for a in range(len(m)):
        m[a]*=decay[a]
        for b in range(len(m)):
            p[a,b]*=decay[a]*decay[b]
        p[a,a]+=noise[a]
    for j in range(n):
        if tau[j]<0:
            i=k+j
            v=k+n+j
            p[i,i]+=q[j]*dt**3/3.
            p[i,v]+=q[j]*dt**2/2.
            p[v,i]+=q[j]*dt**2/2.
            p[v,v]+=q[j]*dt


@njit(cache=True)
def filter_block(tick, eligible, rows, stamps, slot, epoch, values, basis, tau, q, noise, common_q,
                 diagonal=False):
    n,k=basis.shape
    dim=k+2*n
    m=np.zeros(dim)
    p=np.eye(dim)*.25
    for j in range(n):
        p[k+n+j,k+n+j]=q[j] if tau[j]<0 else 0.
    epochs=np.full(n,-1,np.int64)
    have=np.zeros(n,np.bool_)
    slow=np.zeros(n)
    slow_time=np.full(n,-1,np.int64)
    dyn=np.full((len(tick),n,4),np.nan)
    trace=np.full((len(tick),2*k),np.nan)
    error=np.full((len(slot),4),np.nan)
    ix=0
    clock=tick[0]
    for row in range(len(tick)):
        move=np.zeros(k)
        count=0
        innovations=np.zeros(n)
        updated=np.zeros(n,np.bool_)
        while ix<len(slot) and rows[ix]==row:
            j=slot[ix]
            dt=(stamps[ix]-clock)*1e-6
            if dt>0:
                step(m,p,tau,q,common_q,dt)
                clock=stamps[ix]
            if epoch[ix]!=epochs[j]:
                # Rebind local state at the first legal receipt of a new session.
                for s in (k+j,k+n+j):
                    m[s]=0.
                    p[s,:]=0.
                    p[:,s]=0.
                p[k+j,k+j]=.25
                p[k+n+j,k+n+j]=q[j] if tau[j]<0 else 0.
                epochs[j]=epoch[ix]
                slow_time[j]=-1
                have[j]=False
            h=np.zeros(dim)
            h[:k]=basis[j]
            h[k+j]=1.
            v=p@h
            S=max(1e-10,h@v+noise[j])
            err=values[ix]-h@m
            correction=v*(err/S)
            if have[j]:
                innovations[j]=err/np.sqrt(S)
                updated[j]=True
                error[ix,0]=err
                error[ix,1]=np.sqrt(S)
                error[ix,2]=2.*np.sum(h[:k]*p[:k,k+j])
                error[ix,3]=h@p@h
            m+=correction
            p-=np.outer(v,v)/S
            if diagonal:
                # Diagnostic discards all cross-state posterior covariance.
                for a in range(dim):
                    for d in range(dim):
                        if a!=d:
                            p[a,d]=0.
            move+=correction[:k]
            count+=1
            if slow_time[j]<0:
                slow[j]=values[ix]
            else:
                alpha=-np.expm1(-(stamps[ix]-slow_time[j])*1e-6/180.)
                slow[j]+=alpha*(values[ix]-slow[j])
            slow_time[j]=stamps[ix]
            have[j]=True
            ix+=1
        gap=(tick[row]-clock)*1e-6
        if gap>0:
            step(m,p,tau,q,common_q,gap)
            clock=tick[row]
        if eligible[row].any():
            trace[row,:k]=m[:k]
            if count:
                trace[row,k:]=move
        for j in range(n):
            if eligible[row,j] and have[j]:
                dyn[row,j,0]=m[k+j]
                dyn[row,j,1]=basis[j]@m[:k]
                dyn[row,j,2]=dyn[row,j,0]+dyn[row,j,1]-slow[j]
                if updated[j]:
                    dyn[row,j,3]=innovations[j]
    return dyn,trace,error


def dynamic(item, block, diagonal=False):
    cols=block["columns"]
    select=np.isin(item["receipt_slot"],cols)
    source=item["receipt_slot"][select]
    inverse={int(s):j for j,s in enumerate(cols)}
    slot=np.array([inverse[s] for s in source],np.int64)
    stamp=item["receipt_time"][select]
    order=np.lexsort((slot,stamp))
    return filter_block(item["time"],np.isfinite(item["X"][:,cols]),item["receipt_row"][select][order],
                        stamp[order],slot[order],item["receipt_epoch"][select][order],
                        item["receipt_x"][select][order],block["basis"],block["tau"],block["q"],
                        block["R"],block["factor_q"],diagonal)


def dynamic_features(item, blocks):
    output=[]
    for block in blocks:
        states, factors, _=dynamic(item,block)
        output.extend(summaries(states[:,:,j]) for j in range(states.shape[2]))
        output.append(factors)
    return np.column_stack(output)
