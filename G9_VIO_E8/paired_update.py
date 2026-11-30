"""Frozen-prior comparison on identical native track rows. Persist summaries, not raw covariance matrices."""
from io import BytesIO
import numpy as np
from scipy.stats import chi2
from covariance import unpack_tracks,null_basis,for_update,posterior,score,effective,NATIVE
from weights import profile_rows

class BatchObserver:
    def __init__(self,scales):
        self.scales=scales
        self.rows=[]
    def writestr(self,name,raw):
        row={"packet":name,"tracks":0,"native_accept":0,"quality_accept":0,"both":0,"errors":0,
             "nll_sum":{},"accepted_nll_sum":{},"dims":0,"accepted_dims":0}
        profiles={"native":None,"global":("global",self.scales),"quality":("quality",self.scales)}
        group={k:[[],[]] for k in profiles}
        with np.load(BytesIO(raw)) as pack:
            P=pack["P"]
            for fid,h,hf,r,q,dof,keep in unpack_tracks(pack):
                basis=null_basis(hf);hp=basis.T @ h;rp=basis.T @ r
                state_cov=hp @ P @ hp.T
                values={}
                try:
                    for k,model in profiles.items():
                        v=profile_rows(q,model)
                        values[k]=score(effective(basis,state_cov,v),rp)
                except np.linalg.LinAlgError:
                    row["errors"]+=1
                    continue
                row["tracks"]+=1;row["dims"]+=len(rp)
                newkeep=values["quality"][0]<chi2.ppf(.05,dof)
                row["native_accept"]+=int(keep);row["quality_accept"]+=int(newkeep);row["both"]+=int(newkeep and keep)
                for k,(nis,nll) in values.items():
                    row["nll_sum"][k]=row["nll_sum"].get(k,0.)+nll
                    if keep:
                        row["accepted_nll_sum"][k]=row["accepted_nll_sum"].get(k,0.)+nll
                        H,R=for_update(h,hf,r,profile_rows(q,profiles[k]))
                        group[k][0].append(H);group[k][1].append(R)
                if keep:row["accepted_dims"]+=len(rp)
            for k,(Hs,rs) in group.items():
                if not Hs:continue
                try:
                    dx,post=posterior(P,np.vstack(Hs),np.concatenate(rs))
                    row[k+"_delta_p_m"]=float(np.linalg.norm(dx[12:15]))
                    row[k+"_delta_v_m_s"]=float(np.linalg.norm(dx[6:9]))
                    row[k+"_post_p_trace"]=float(np.trace(post[12:15,12:15]))
                except np.linalg.LinAlgError:row["errors"]+=1
        self.rows.append(row)
