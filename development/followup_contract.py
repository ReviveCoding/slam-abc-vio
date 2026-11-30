"""Registration and causal allocation of one transferable C expansion call."""
import hashlib
import math
import re
import json


def checkpoint(links,proposal):
    def native(value):
        return value.tolist()
    payload=dict(links=links,proposal=proposal)
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),default=native,
                                     allow_nan=False).encode()).hexdigest()


def validate(spec):
    for key in ('start_s','candidate_cap','samples','seed','additional_call_allowance'):
        if type(spec[key]) is not int or spec[key]<0:
            raise ValueError('Invalid follow-up '+key)
    if not 8<=spec['candidate_cap']<=128 or spec['samples']<1 or spec['additional_call_allowance']!=1:
        raise ValueError('Invalid matched candidate or call budget')
    for key in ('cpu_cap_ms','cpu_match_tolerance_ms'):
        if type(spec[key]) not in (int,float) or not math.isfinite(spec[key]) or spec[key]<0:
            raise ValueError('Invalid follow-up CPU limit')
    pair=spec['broken_pair_ns']
    if len(pair)!=2 or any(type(n)!=int for n in pair) or not 0<pair[0]<pair[1]:
        raise ValueError('Invalid registered diagnostic interval')
    for key in ('checkpoint_sha256','source_run_sha256','draws_sha256'):
        if not re.fullmatch('[0-9a-f]{64}',spec[key]):
            raise ValueError('Invalid follow-up digest')


def draws(spec):
    import numpy as np
    rng=np.random.default_rng(spec['seed'])
    out=np.array([rng.choice(spec['candidate_cap'],6,replace=False) for _ in range(spec['samples'])],dtype='<i8')
    if hashlib.sha256(out.tobytes()).hexdigest()!=spec['draws_sha256']:
        raise ValueError('RANSAC samples differ from registration')
    return out


class CallTransfer:
    """Reserve the next ordinary call following the focal pair and vary its recipient."""
    def __init__(self,spec):
        validate(spec)
        self.spec=spec
        self.target=tuple(spec['broken_pair_ns'])
        self.mode=spec['allocation']
        if self.mode not in ('as_registered','target_failed_interval','reassigned_eligible'):
            raise ValueError('Unknown follow-up allocation')
        self.draws=draws(spec)
        self.restored=False
        self.donor=None
        self.stratum=None
        self.used=False

    def ordinary_call(self,pair,allowed):
        if self.restored and allowed and pair[0]>=self.target[1] and self.donor is None:
            self.donor=pair
            return False
        return allowed

    def spend(self,pair,reason,depth,failed):
        if not self.restored or self.used:
            return False
        stratum=(reason,depth//8)
        if pair==self.target and failed:
            self.stratum=stratum
        if self.mode=='as_registered':
            selected=pair==self.donor
        elif self.mode=='target_failed_interval':
            selected=pair==self.target and failed
        else:
            selected=pair[0]>=self.target[1] and failed and self.stratum==stratum
        self.used=selected
        return selected
