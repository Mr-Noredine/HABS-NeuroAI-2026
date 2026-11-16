"""Extracteur temporel unique ; les labels n'entrent jamais dans cette couche."""
from fractions import Fraction
import warnings
import numpy as np
from scipy.signal import resample_poly, welch
from .config import FeatureConfig
from .constants import BANDS, REGIONS, SPATIAL_CHANNELS
from .signals import electrode_region, physiological_features, read_window, gaze_layout, pupil_series

VERSION='habs_physical_temporal_v3'
PHYSIO_NAMES={'ecg_bpm':('ecg','bpm'),'ecg_rr_variability':('ecg','rr_sd_short'),
              'ecg_rmssd':('ecg','rmssd_short'),'gsr_median_us':('eda','level_us'),
              'gsr_std_us':('eda','spread_us'),'gsr_slope_us_s':('eda','slope_us_s'),
              'gsr_phasic_us_s':('eda','positive_derivative_us_s'),
              'resp_std':('resp','spread'),'resp_slow_power':('resp','slow_power')}


def feature_schema():
    base={f'eeg__{b}_{r}' for b in BANDS for r in REGIONS}
    base|={f'eeg__{b}_relative' for b in BANDS}
    base|={f'eeg__entropy_{r}' for r in REGIONS}
    base|={f'eeg__{b}_{c}' for b in BANDS for c in SPATIAL_CHANNELS}
    base|={'eeg__alpha_asymmetry','eeg__theta_beta_frontal','eeg__beta_alpha_posterior'}
    base|={f'{m}__{n}' for m,n in PHYSIO_NAMES.values()}
    base|={'pupil__median','pupil__spread','pupil__slope'}
    return sorted(f'{m}__{w}_{name}' for item in base for m,name in [item.split('__')]
                  for w in ('early','late','delta'))


SCHEMA=frozenset(feature_schema())


def predictor_fields(rows_or_mapping):
    keys=set(rows_or_mapping) if isinstance(rows_or_mapping,dict) else set().union(*(r.keys() for r in rows_or_mapping))
    return sorted(keys & SCHEMA)


def _eeg(data,names,fs,config):
    result={}
    if data.ndim!=2 or data.shape[0]!=len(names) or data.shape[1]<2*fs:
        raise ValueError('Fenêtre EEG invalide')
    finite=np.isfinite(data).all(1)
    span=np.ptp(np.where(np.isfinite(data),data,0),axis=1)
    good=finite & (span>=.5) & (span<=350.)
    result['quality__eeg_valid_fraction']=float(good.mean())
    if good.sum()<4 or good.mean()<1-config.max_bad_fraction: return result
    data=np.asarray(data[good],float); names=np.array(names)[good]
    data-=np.median(data,axis=0,keepdims=True)
    data-=data.mean(1,keepdims=True)
    ratio=Fraction(config.sampling_hz/fs).limit_denominator(10000)
    data=resample_poly(data,ratio.numerator,ratio.denominator,axis=1)
    fs=fs*ratio.numerator/ratio.denominator
    freq,psd=welch(data,fs=fs,nperseg=min(data.shape[1],round(2*fs)),axis=1)
    total_mask=(freq>=1)&(freq<=42)
    total=np.trapezoid(psd[:,total_mask],freq[total_mask],axis=1)
    bands={b:np.trapezoid(psd[:,(freq>=lo)&(freq<=hi)],freq[(freq>=lo)&(freq<=hi)],axis=1)
           for b,(lo,hi) in BANDS.items()}
    regions=np.array([electrode_region(str(n)) for n in names])
    by_name={str(n).lower():i for i,n in enumerate(names)}
    for band,power in bands.items():
        result[f'eeg__{band}_relative']=float(np.median(power/np.maximum(total,1e-12)))
        for region in REGIONS:
            vals=power[regions==region]
            result[f'eeg__{band}_{region}']=float(np.log1p(np.median(vals))) if len(vals) else np.nan
        if config.spatial:
            for channel in SPATIAL_CHANNELS:
                ix=by_name.get(channel.lower())
                result[f'eeg__{band}_{channel}']=float(np.log1p(power[ix])) if ix is not None else np.nan
    alpha=bands['alpha']
    if 'f3' in by_name and 'f4' in by_name:
        result['eeg__alpha_asymmetry']=float(np.log1p(alpha[by_name['f4']])-np.log1p(alpha[by_name['f3']]))
    for region in REGIONS:
        sub=psd[regions==region][:,total_mask]
        probability=sub/np.maximum(sub.sum(1,keepdims=True),1e-12)
        result[f'eeg__entropy_{region}']=float(np.median(-np.sum(probability*np.log(np.maximum(probability,1e-12)),1)/np.log(sub.shape[1]))) if len(sub) else np.nan
    result['eeg__theta_beta_frontal']=result['eeg__theta_frontal']-result['eeg__beta_frontal']
    result['eeg__beta_alpha_posterior']=result['eeg__beta_posterior']-result['eeg__alpha_posterior']
    result['quality__eeg_muscle_index']=float(np.quantile(bands['gamma']/np.maximum(total-bands['delta'],1e-12),.9))
    return result


class FeatureEngine:
    def __init__(self,config=None):
        self.config=config or FeatureConfig()

    def from_raw(self,raw):
        """Raw couvre les dix secondes de vidéo ; sorties début, fin, différence."""
        result={f:np.nan for f in SCHEMA}
        blocks=[]
        for tag,(lo,hi) in zip(('early','late'),self.config.windows):
            fs=raw['eeg_fs']; a,b=round(lo*fs),round(hi*fs)
            current=_eeg(raw['eeg'][:,a:b],raw['eeg_names'],fs,self.config)
            if self.config.physio:
                window={}
                for name in ('ecg','gsr','resp'):
                    sensor=raw.get(name)
                    if sensor is not None:
                        values,rate,unit=sensor
                        window[name]=(values[round(lo*rate):round(hi*rate)],rate,unit)
                phys=physiological_features(window)
                for key,(modality,field) in PHYSIO_NAMES.items():
                    current[f'{modality}__{field}']=phys[key]
                for modality in ('ecg','eda','resp'):
                    current[f'quality__{modality}_available']=float(any(np.isfinite(v) for k,v in current.items() if k.startswith(modality+'__')))
            pupil=raw.get('pupil')
            if self.config.pupil and pupil is not None:
                values=pupil[round(lo*4):round(hi*4)]
                if len(values)>=4 and np.isfinite(values).all():
                    current.update(pupil__median=float(np.median(values)),pupil__spread=float(np.std(values)),
                                   pupil__slope=float(np.polyfit(np.arange(len(values))/4,values,1)[0]))
            for key,value in current.items():
                modality,name=key.split('__')
                result[f'{modality}__{tag}_{name}']=float(value)
            blocks.append(current)
        for key in blocks[0].keys() & blocks[1].keys():
            if key.startswith('quality__'): continue
            modality,name=key.split('__')
            result[f'{modality}__delta_{name}']=float(blocks[1][key]-blocks[0][key])
        return result

    def from_reader(self,reader,layout,onset,duration,*,gaze=None):
        seconds=max(w[1] for w in self.config.windows)
        if not np.isfinite(duration) or duration+.02<seconds or onset+seconds>float(reader.getFileDuration())+.001:
            raise ValueError('Vidéo trop courte pour les fenêtres configurées')
        raw=read_window(reader,layout,onset,seconds)
        if gaze is not None and self.config.pupil:
            raw['pupil']=pupil_series(reader,gaze,onset,seconds)
        return self.from_raw(raw)
