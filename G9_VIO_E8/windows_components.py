"""Windows component smoke tests using development sensors and the frozen code."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from paths import ROOT,e7
from runner import cut,arms,replay_one
from scoring import refs,stats
from freeze import verify
def main():
    verify();up=ROOT.parent/'stereo_msckf';save=ROOT/'windows_checks'
    results={}
    for f,off,dur,names in [('V2_01_easy',0.,12.,['measured_auto','measured_off','measured_fixed','fixed_auto','fixed_off','fixed_fixed','candidate','global_native','quality_native','native_quality','quality_quality','global_global']),('V2_03_difficult',20.,12.,['E7','hybrid_joint','candidate'])]:
        cache=ROOT/'development_data'/(f+'.npz');s,m=e7.load_sensors(cache);s=cut(s,off,dur);t=s['stamps'];p,r,ok=refs(cache,t)
        fixed=[];result={}
        for name in names:
            arr,log=replay_one(s,m,up,arms()[name],fixed);v=stats(t,arr['state'],p,r,ok)
            if name=='measured_auto':fixed=log['zupt_frames']
            result[name]=dict(first_s=v['first_publish_s'],rpe1_m=v['1']['position_m'],published=log['published'],zupt=log['zupt_frames'],failure=log['failure'],wall_s=log['wall_s'])
        results[f]=result
    e7.write_json(save/'component_checks.json',results)
if __name__=='__main__':main()
