"""Small regression, causality, and geometry checks with a known development cache."""
import os
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[v]="1"
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from paths import ROOT,e7
from runner import arms,cut,replay_one
from scoring import rel
from motion import pnp_step
from startup import StereoFrame
def run(cache,up,expected):
    s,info=e7.load_sensors(cache);cfg=e7.replay.config_from_trace(info["config"])
    for mode,old in (("measured_auto","A"),("E7","stereo_imu")):
        arr,log=replay_one(s,info,up,arms()[mode])
        with np.load(expected/old/"trajectory.npz") as z:
            np.testing.assert_array_equal(arr["state"],z["state"])
        assert not log["failure"]
    arr,log=replay_one(s,info,up,arms()["candidate"])
    short,l2=replay_one(cut(s,0.,5.),info,up,arms()["candidate"])
    np.testing.assert_array_equal(arr["state"][:len(short["ns"])],short["state"])
    dynamic=[e for e in log['preinit_events'] if e.get('choice')=='confirmed']
    assert dynamic and all(e['fit_end']<e['validation_from']<e['stamp'] for e in dynamic)
    rng=np.random.default_rng(651);X=np.c_[rng.uniform(-1,1,(40,2)),rng.uniform(2,4,40)]
    R=Rotation.from_rotvec([.02,-.035,.04]).as_matrix();v=np.array([.08,.02,-.01])
    y=X @ R.T+v; z=np.c_[y[:,:2]/y[:,2:],np.full((40,2),np.nan)]
    f=StereoFrame(0,np.arange(40),z,X)
    step,count=pnp_step(f,f.ids,z,cfg)
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=v
    C=cfg.T_imu_cam0
    np.testing.assert_allclose(step,np.linalg.solve(C,np.linalg.solve(T,C)),atol=1e-5);assert count==40
    t=np.arange(500,dtype=np.int64)*50000000;r=Rotation.from_rotvec(np.tile([.1,.2,.3],(500,1)))
    p=np.arange(1500).reshape(500,3)*.001
    A=Rotation.from_rotvec([.7,-.6,.3]);x=np.c_[A.apply(p)+[1,2,3],(A*r).as_quat(),np.ones((500,3))]
    for h in (1,5,10,20):
        j,d,a=rel(t,x,p,r,np.ones(500,bool),h)
        assert len(j)==500-20*h and np.max(d)<1e-10 and np.max(a)<1e-10
    return {"development_fixture":info["sequence"],"A_and_E7_state_exact":True,"sensor_prefix_causality_exact":True,"disjoint_validation_times":True,"PnP_with_all_current_right_missing":True,"RPE_gauge_invariance_four_horizons":True}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("cache","up","expected","out"):p.add_argument(k,type=Path)
    a=p.parse_args();e7.write_json(a.out,run(a.cache,a.up,a.expected))
