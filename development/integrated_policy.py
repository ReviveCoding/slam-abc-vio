"""Identity of the development-calibrated initializer carried into F-cross and G."""
import hashlib
import json
import math
from pathlib import Path

from development.contracts import InputRejected
from development.integrated import FIT, CAL, SELECT

HEADS = ('rotation', 'translation')
FEATURES = ('elapsed','chain','flow','parallax','depth','cells','weak_rotation','weak_translation',
            'excitation','gap','residual','fit_rms','overlap','new_area')
SIMPLE_READINESS = ('elapsed', 'chain', 'fit_rms', 'geometry')
BACKEND_SETTINGS = {'visual', 'weight', 'gate', 'zupt', 'reset', 'gravity'}


def initialization_settings(settings):
    return {k:v for k,v in settings.items() if k not in BACKEND_SETTINGS | {'mode','coordinate_frame','seed'}}


def registered_json(asset):
    try:
        contents=Path(asset['path']).read_bytes()
        if hashlib.sha256(contents).hexdigest()!=asset['sha256']:
            raise InputRejected('Registered file checksum mismatch')
        value=json.loads(contents)
        if not isinstance(value,dict):
            raise ValueError('expected an object')
        return value
    except (OSError,KeyError,TypeError,ValueError) as exc:
        raise InputRejected(f'Invalid registered JSON: {exc}') from exc


def finite(value):
    return type(value) in (float,int) and math.isfinite(value)


def vector(value,length):
    return isinstance(value,list) and len(value)==length and all(map(finite,value))


def model_for(case):
    cfg=case['settings']
    policy=cfg['readiness']
    selected=(case['study'] in ('F-cross','G') and
              (cfg['init']=='research' or case.get('condition','').startswith('selected')))
    binding=None
    card=None
    if selected and case.get('selection_file'):
        card=registered_json(case['selection_file'])
        setting_key='selected_automatic' if cfg['mode']=='automatic' else 'selected_initialization'
        chosen=card.get(setting_key)
        if not isinstance(chosen,dict) or initialization_settings(cfg)!=initialization_settings(chosen):
            raise InputRejected('Initialization differs from development selection')
    if cfg['init']!='research' or (cfg['mode']=='normal' and not selected):
        return None,None
    asset=case.get('model_file')
    if not asset and ('model' in case or policy in (*SIMPLE_READINESS,'probability') or cfg['residual'] in ('ridge','bias')):
        raise InputRejected('Missing registered development model file')
    if not asset:
        return None,None
    fit=registered_json(asset)
    if card and card.get('model_file'):
        registered=card['model_file']
        if not isinstance(registered,dict) or registered.get('sha256')!=asset['sha256']:
            raise InputRejected('Model file differs from development selection')
    splits=dict(fit=list(FIT),calibration=list(CAL),selection=list(SELECT))
    model=fit.get('model')
    if fit.get('status')!='development_only' or fit.get('splits')!=splits or not isinstance(model,dict):
        raise InputRejected('Model development split or calibration status is invalid')
    if policy in SIMPLE_READINESS:
        thresholds=model.get('readiness_thresholds')
        cutoff=thresholds.get(policy) if isinstance(thresholds,dict) else None
        points=fit.get('calibration_operating_points',[])
        if type(cutoff) not in (int,float) or not math.isfinite(cutoff) or not isinstance(points,list) or not any(
                isinstance(p,dict) and p.get('policy')==policy and p.get('threshold')==cutoff
                and p.get('assessable_flights')==len(CAL) and type(p.get('false_publication_rate')) in (int,float)
                and 0<=p['false_publication_rate']<=.05 for p in points):
            raise InputRejected('Insufficient calibration evidence for '+policy)
        binding=dict(policy=policy,settings=initialization_settings(cfg),splits=splits,threshold=cutoff,
                     model_sha256=asset['sha256'],filter_variant=case['filter_variant'],
                     geometry_seed=case['geometry_seed'],frontend_seed=case['frontend_seed'],
                     coordinate_frame=cfg['coordinate_frame'],seed=cfg['seed'])
        if selected and (card is None or card.get('selected_calibration')!=binding):
            raise InputRejected('Calibrated policy differs from development selection or selection file missing')
    if policy=='probability':
        for h in HEADS:
            head=model.get(h)
            if (not isinstance(head,dict) or not all(vector(head.get(k),len(FEATURES)) for k in ('mean','scale','coef'))
                or min(head['scale'])<=0 or not all(finite(head.get(k)) for k in ('intercept','threshold'))
                or not all(finite(head.get(k,0.)) for k in ('calibration_slope','calibration_offset'))):
                raise InputRejected('Invalid calibrated readiness model for '+h)
    if cfg['residual'] in ('ridge','bias'):
        coef=model.get('residual_coef')
        if (not vector(model.get('residual_mean'),3) or not vector(model.get('residual_scale'),3)
            or min(model['residual_scale'])<=0 or not isinstance(coef,list) or len(coef)!=4
            or not all(vector(row,3) for row in coef)):
            raise InputRejected('Invalid calibrated residual model')
        if cfg['residual']=='bias' and model.get('sign_validated'):
            axes=model.get('validated_axes')
            if not isinstance(axes,list) or len(axes)!=3 or not all(type(v) is bool for v in axes):
                raise InputRejected('Invalid residual bias axes')
    return model,binding
